use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use arc_swap::ArcSwap;
use parking_lot::Mutex;

/// 可复用缓冲对象：在双 buffer 切换回收后清空内部容器并保留容量，减少反复分配。
pub trait Reusable: Default {
    fn reset(&mut self);
}

/// 面向读多写少场景的双 Buffer 容器。
///
/// 设计要点：
/// 1. 维护两个槽位 `slots[0]`、`slots[1]` 与原子下标 `active`；读路径仅做无锁
///    `load_full()` 并通过双检 `active` 避免读到正在被替换的备槽。
/// 2. 写路径通过 `writer` 互斥串行化：先将备槽与 `T::default()` 占位对象交换，
///    再轮询 `Arc::try_unwrap` 等待旧读引用归零以复用其内存；若超时仍有读线程
///    持有旧快照，则降级为新分配对象，绝不阻塞读线程。
/// 3. 支持 [`DoubleBuffer::patch_or_rebuild`]：回收旧备槽后**不执行 reset**，直接
///    在其上原地应用增量 patch，实现亚毫秒级双 buffer 增量切换；若无法回收或
///    patch 判定需要全量重建，则自动回退到全量 `full_build`。
/// 4. 读路径必须只使用 `load_full()` 而不是 `ArcSwap::load()` 守卫，以确保旧
///    `Arc` 引用可被正确回收复用。
pub struct DoubleBuffer<T> {
    slots: [ArcSwap<T>; 2],
    active: AtomicUsize,
    writer: Mutex<()>,
    reclaim_wait: Duration,
}

impl<T: Reusable> DoubleBuffer<T> {
    pub fn new(initial: T, reclaim_wait: Duration) -> Self {
        Self {
            slots: [
                ArcSwap::from_pointee(initial),
                ArcSwap::from_pointee(T::default()),
            ],
            active: AtomicUsize::new(0),
            writer: Mutex::new(()),
            reclaim_wait,
        }
    }

    pub fn load(&self) -> Arc<T> {
        loop {
            let i = self.active.load(Ordering::Acquire);
            let v = self.slots[i].load_full();
            if self.active.load(Ordering::Acquire) == i {
                return v;
            }
        }
    }

    pub fn active_index(&self) -> usize {
        self.active.load(Ordering::Acquire)
    }

    /// 在备槽上重建并原子切换为新 active，返回本次是否成功复用了旧备槽内存。
    pub fn update<F: FnOnce(&mut T) -> Result<()>>(&self, build: F) -> Result<bool> {
        let _guard = self.writer.lock();
        let standby = 1 - self.active.load(Ordering::Acquire);
        let old = self.slots[standby].swap(Arc::new(T::default()));
        let (mut buf, reused) = match self.try_reclaim(old) {
            Some(mut t) => {
                t.reset();
                (t, true)
            }
            None => (T::default(), false),
        };
        build(&mut buf)?;
        self.slots[standby].store(Arc::new(buf));
        self.active.store(standby, Ordering::Release);
        Ok(reused)
    }

    /// 尝试回收备槽并在不清空旧状态的情况下原地增量应用 `patch_fn`；
    /// 若备槽无法回收，或 `patch_fn` 返回 `Ok(false)`（例如备槽未初始化/日志断档），
    /// 则回退为调用 `full_build` 全量重建。返回 `(reused, was_patched)`。
    pub fn patch_or_rebuild<P, B>(&self, patch_fn: P, full_build: B) -> Result<(bool, bool)>
    where
        P: FnOnce(&mut T) -> Result<bool>,
        B: FnOnce(&mut T) -> Result<()>,
    {
        let _guard = self.writer.lock();
        let standby = 1 - self.active.load(Ordering::Acquire);
        let old = self.slots[standby].swap(Arc::new(T::default()));
        match self.try_reclaim(old) {
            Some(mut buf) => {
                if patch_fn(&mut buf)? {
                    self.slots[standby].store(Arc::new(buf));
                    self.active.store(standby, Ordering::Release);
                    Ok((true, true))
                } else {
                    buf.reset();
                    full_build(&mut buf)?;
                    self.slots[standby].store(Arc::new(buf));
                    self.active.store(standby, Ordering::Release);
                    Ok((true, false))
                }
            }
            None => {
                let mut buf = T::default();
                full_build(&mut buf)?;
                self.slots[standby].store(Arc::new(buf));
                self.active.store(standby, Ordering::Release);
                Ok((false, false))
            }
        }
    }

    fn try_reclaim(&self, mut arc: Arc<T>) -> Option<T> {
        let deadline = Instant::now() + self.reclaim_wait;
        loop {
            match Arc::try_unwrap(arc) {
                Ok(t) => return Some(t),
                Err(a) => {
                    if Instant::now() >= deadline {
                        return None;
                    }
                    arc = a;
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::Barrier;
    use std::thread;

    #[derive(Default)]
    struct TestBuf {
        valid: bool,
        version: u64,
        data: Vec<u64>,
    }

    impl Reusable for TestBuf {
        fn reset(&mut self) {
            self.valid = false;
            self.version = 0;
            self.data.clear();
        }
    }

    #[test]
    fn update_and_reuse() {
        let db = DoubleBuffer::new(
            TestBuf {
                valid: true,
                version: 1,
                data: vec![1],
            },
            Duration::from_millis(100),
        );
        assert_eq!(db.load().version, 1);

        let reused1 = db
            .update(|b| {
                b.valid = true;
                b.version = 2;
                b.data.push(2);
                Ok(())
            })
            .unwrap();
        assert!(reused1);
        assert_eq!(db.load().version, 2);

        let reused2 = db
            .update(|b| {
                b.valid = true;
                b.version = 3;
                b.data.push(3);
                Ok(())
            })
            .unwrap();
        assert!(reused2);
        assert_eq!(db.load().version, 3);
    }

    #[test]
    fn patch_reuses_without_reset_and_falls_back() {
        let db = DoubleBuffer::new(
            TestBuf {
                valid: true,
                version: 1,
                data: vec![10],
            },
            Duration::from_millis(100),
        );
        // 初始 slot 1 为未初始化 (valid=false)，返回 Ok(false) 触发 full_build
        let (reused, patched) = db
            .patch_or_rebuild(
                |b| {
                    if !b.valid {
                        return Ok(false);
                    }
                    b.data.push(99);
                    b.version = 2;
                    Ok(true)
                },
                |b| {
                    b.valid = true;
                    b.version = 2;
                    b.data = vec![10, 20];
                    Ok(())
                },
            )
            .unwrap();
        assert!(reused);
        assert!(!patched);
        assert_eq!(db.load().data, vec![10, 20]);

        // 现在备槽 slot 0 已初始化 (valid=true, data=[10])，直接原地 patch 不 reset
        let (reused2, patched2) = db
            .patch_or_rebuild(
                |b| {
                    if !b.valid {
                        return Ok(false);
                    }
                    b.data.push(30);
                    b.version = 3;
                    Ok(true)
                },
                |_b| unreachable!("不应触发 full_build"),
            )
            .unwrap();
        assert!(reused2);
        assert!(patched2);
        assert_eq!(db.load().data, vec![10, 30]);
        assert_eq!(db.load().version, 3);
    }

    #[test]
    fn fallback_when_reader_holds_standby() {
        let db = DoubleBuffer::new(
            TestBuf {
                valid: true,
                version: 1,
                data: vec![1],
            },
            Duration::from_millis(20),
        );
        let held = db.load();
        assert_eq!(held.version, 1);

        db.update(|b| {
            b.valid = true;
            b.version = 2;
            Ok(())
        })
        .unwrap();
        let reused = db
            .update(|b| {
                b.valid = true;
                b.version = 3;
                Ok(())
            })
            .unwrap();
        assert!(!reused);
        assert_eq!(db.load().version, 3);
        assert_eq!(held.version, 1);
    }

    #[test]
    fn concurrent_readers_never_see_placeholder() {
        let db = Arc::new(DoubleBuffer::new(
            TestBuf {
                valid: true,
                version: 0,
                data: vec![0],
            },
            Duration::from_millis(50),
        ));
        let stop = Arc::new(AtomicBool::new(false));
        let barrier = Arc::new(Barrier::new(5));
        let mut handles = Vec::new();

        for _ in 0..4 {
            let db_c = Arc::clone(&db);
            let stop_c = Arc::clone(&stop);
            let bar_c = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                bar_c.wait();
                let mut reads = 0u64;
                loop {
                    let snap = db_c.load();
                    assert!(snap.valid, "读线程看到了占位 Default 对象!");
                    reads += 1;
                    if stop_c.load(Ordering::Acquire) {
                        break;
                    }
                }
                reads
            }));
        }

        barrier.wait();
        for v in 1..=100u64 {
            db.update(|b| {
                b.valid = true;
                b.version = v;
                b.data.push(v);
                Ok(())
            })
            .unwrap();
        }
        stop.store(true, Ordering::Release);

        for h in handles {
            assert!(h.join().unwrap() > 0);
        }
        assert_eq!(db.load().version, 100);
    }

    #[test]
    fn failed_update_keeps_active() {
        let db = DoubleBuffer::new(
            TestBuf {
                valid: true,
                version: 7,
                data: vec![7],
            },
            Duration::from_millis(50),
        );
        let res = db.update(|_b| anyhow::bail!("boom"));
        assert!(res.is_err());
        assert_eq!(db.load().version, 7);
        assert!(db.load().valid);
    }
}
