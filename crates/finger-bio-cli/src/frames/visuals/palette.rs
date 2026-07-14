pub(super) type Rgb = [u8; 3];

pub(super) const KEYPOINT: Rgb = [255, 196, 64];
pub(super) const ENDING: Rgb = [34, 211, 238];
pub(super) const BIFURCATION: Rgb = [244, 63, 94];
pub(super) const SPUR: Rgb = [251, 146, 60];
pub(super) const GAP: Rgb = [74, 222, 128];

pub(super) const ENDPOINT_ORDINARY: Rgb = ENDING;
pub(super) const ENDPOINT_BORDER: Rgb = [96, 165, 250];
pub(super) const ENDPOINT_UNCERTAIN: Rgb = [232, 121, 249];

pub(super) const SOFT_CONTINUATION: Rgb = GAP;
pub(super) const SOFT_JUNCTION: Rgb = ENDPOINT_UNCERTAIN;
pub(super) const BRANCH_ANOMALY: Rgb = [250, 204, 21];

pub(super) const CANDIDATE: Rgb = SPUR;
pub(super) const REJECTED: Rgb = [249, 115, 22];
pub(super) const TRACE_MASK: Rgb = [255, 128, 0];

pub(super) const SKELETON: Rgb = [255, 255, 0];
pub(super) const SKELETON_MUTED: Rgb = [96, 96, 96];
pub(super) const SKELETON_VECTOR_BG: Rgb = [128, 128, 128];

pub(super) const RIDGE_COURSE: Rgb = [16, 185, 129];
pub(super) const RIDGE_SAMPLE: Rgb = BRANCH_ANOMALY;
pub(super) const RIDGE_COURSE_CANDIDATE: Rgb = BRANCH_ANOMALY;
pub(super) const RIDGE_COURSE_EXCLUDED: Rgb = [148, 163, 184];
pub(super) const RIDGE_INTERPOLATED: Rgb = CANDIDATE;
pub(super) const RIDGE_OBSERVED_INFERRED: Rgb = BRANCH_ANOMALY;

pub(super) const RIDGEMAP_ENDPOINT: Rgb = ENDPOINT_ORDINARY;
pub(super) const RIDGEMAP_JUNCTION: Rgb = [255, 0, 128];
pub(super) const RIDGEMAP_SPUR: Rgb = SPUR;
pub(super) const RIDGEMAP_BOUNDARY_EXIT: Rgb = [168, 85, 247];
pub(super) const RIDGEMAP_INTERPOLATION_ANCHOR: Rgb = CANDIDATE;
pub(super) const RIDGEMAP_PROJECTION_ANCHOR: Rgb = [255, 255, 255];

pub(super) const ADJACENCY_ORTHOGONAL: Rgb = ENDING;
pub(super) const ADJACENCY_DIAGONAL: Rgb = CANDIDATE;

pub(super) const CONTACT_BLOB: Rgb = BIFURCATION;
pub(super) const CONTACT_SELECTED: Rgb = [0, 0, 0];
pub(super) const CONTACT_UNSELECTED: Rgb = [255, 255, 255];

pub(super) const DESCRIPTOR_UNUSED: Rgb = SKELETON_VECTOR_BG;
pub(super) const DESCRIPTOR_ONE: Rgb = [245, 158, 11];
pub(super) const DESCRIPTOR_ZERO: Rgb = [37, 99, 235];
