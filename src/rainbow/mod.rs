//! Rainbow Radiance Engine (`rainbow`): Pure-Integer Sun Lens-Flare + Sword Fresnel BRDF +
//! `4x4` Mirror-PU Radiance Cascade + `u64` Promotion Bit-Wave + Sound CDCL Search.

mod cdcl;
pub mod eval;
pub mod grassmann;
mod search;

pub use eval::{RainbowEval, RainbowEvalOut, RainbowSpectrum};
pub use grassmann::{ALL_RAYS, BETWEEN, GrassmannOverload, LINE_THROUGH, matroid_grassmann_solve};
pub use search::{RainbowSearch, RainbowSearchStats};
