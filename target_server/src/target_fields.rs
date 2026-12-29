use crate::pb::model::Target;

pub const NUM_DIMS: usize = 13;

/// 单个定向维度的静态元信息（值域密度、是否含 exclude、是否预并入 no_include）。
#[derive(Debug, Clone, Copy)]
pub struct DimMeta {
    pub id: usize,
    pub name: &'static str,
    /// `Some(max)` 表示小值域维度，0..=max 使用密集 `Vec<RoaringBitmap>` 索引（超出则落入 overflow）
    pub dense_max: Option<u64>,
    pub has_exclude: bool,
    /// `true` 表示预计算 `effective[v] = raw[v] | no_include`，检索时一次原地 `&=`
    pub premerge_no_include: bool,
}

/// 定向表 `Target` 支持的全部定向维度名称（唯一事实来源）。
pub const TARGET_DIM_NAMES: [&str; NUM_DIMS] = [
    "age",
    "gender",
    "region",
    "interest",
    "crowd",
    "os",
    "network",
    "carrier",
    "device_brand",
    "app_category",
    "slot",
    "hour",
    "weekday",
];

pub const DIM_METAS: [DimMeta; NUM_DIMS] = [
    DimMeta {
        id: 0,
        name: "age",
        dense_max: Some(6),
        has_exclude: false,
        premerge_no_include: true,
    },
    DimMeta {
        id: 1,
        name: "gender",
        dense_max: Some(2),
        has_exclude: false,
        premerge_no_include: true,
    },
    DimMeta {
        id: 2,
        name: "region",
        dense_max: Some(50),
        has_exclude: true,
        premerge_no_include: false,
    },
    DimMeta {
        id: 3,
        name: "interest",
        dense_max: None,
        has_exclude: true,
        premerge_no_include: false,
    },
    DimMeta {
        id: 4,
        name: "crowd",
        dense_max: None,
        has_exclude: true,
        premerge_no_include: false,
    },
    DimMeta {
        id: 5,
        name: "os",
        dense_max: Some(3),
        has_exclude: false,
        premerge_no_include: true,
    },
    DimMeta {
        id: 6,
        name: "network",
        dense_max: Some(4),
        has_exclude: false,
        premerge_no_include: true,
    },
    DimMeta {
        id: 7,
        name: "carrier",
        dense_max: Some(3),
        has_exclude: false,
        premerge_no_include: true,
    },
    DimMeta {
        id: 8,
        name: "device_brand",
        dense_max: Some(20),
        has_exclude: false,
        premerge_no_include: true,
    },
    DimMeta {
        id: 9,
        name: "app_category",
        dense_max: Some(30),
        has_exclude: false,
        premerge_no_include: true,
    },
    DimMeta {
        id: 10,
        name: "slot",
        dense_max: Some(20),
        has_exclude: false,
        premerge_no_include: true,
    },
    DimMeta {
        id: 11,
        name: "hour",
        dense_max: Some(23),
        has_exclude: false,
        premerge_no_include: true,
    },
    DimMeta {
        id: 12,
        name: "weekday",
        dense_max: Some(7),
        has_exclude: false,
        premerge_no_include: true,
    },
];

const EMPTY: &[u64] = &[];

#[inline]
pub fn dim_meta(id: usize) -> &'static DimMeta {
    &DIM_METAS[id]
}

#[inline]
pub fn dim_id_by_name(name: &str) -> Option<usize> {
    DIM_METAS.iter().find(|m| m.name == name).map(|m| m.id)
}

/// 将 `Target` 的真实字段映射为 `(维度名, include 列表, exclude 列表)`，
/// 顺序与 [`TARGET_DIM_NAMES`] / [`DIM_METAS`] 一致。
pub fn target_dims(t: &Target) -> [(&'static str, &[u64], &[u64]); NUM_DIMS] {
    [
        ("age", t.age.as_slice(), EMPTY),
        ("gender", t.gender.as_slice(), EMPTY),
        ("region", t.region.as_slice(), t.exclude_region.as_slice()),
        (
            "interest",
            t.interest.as_slice(),
            t.exclude_interest.as_slice(),
        ),
        ("crowd", t.crowd.as_slice(), t.exclude_crowd.as_slice()),
        ("os", t.os.as_slice(), EMPTY),
        ("network", t.network.as_slice(), EMPTY),
        ("carrier", t.carrier.as_slice(), EMPTY),
        ("device_brand", t.device_brand.as_slice(), EMPTY),
        ("app_category", t.app_category.as_slice(), EMPTY),
        ("slot", t.slot.as_slice(), EMPTY),
        ("hour", t.hour.as_slice(), EMPTY),
        ("weekday", t.weekday.as_slice(), EMPTY),
    ]
}

pub fn is_target_dim(name: &str) -> bool {
    dim_id_by_name(name).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn target_dim_names_and_metas_match() {
        let t = Target::default();
        let names: Vec<&str> = target_dims(&t).into_iter().map(|(n, _, _)| n).collect();
        assert_eq!(names, TARGET_DIM_NAMES);
        for (idx, meta) in DIM_METAS.iter().enumerate() {
            assert_eq!(meta.id, idx);
            assert_eq!(meta.name, TARGET_DIM_NAMES[idx]);
            assert_eq!(dim_id_by_name(meta.name), Some(idx));
        }
        assert!(is_target_dim("crowd"));
        assert!(!is_target_dim("unknown_dim"));
    }
}
