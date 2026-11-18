//! Optional calibration recipe: temperature scaling and a decision threshold.
//!
//! The file is plain JSON because the tuning scripts write it:
//! `{"temperature": 0.83, "threshold": 0.62}`. Absent fields keep the checkpoint default.

use std::path::Path;

use serde::Deserialize;

use crate::error::{Error, Result};

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Recipe {
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub threshold: Option<f32>,
    /// Maximum-F1 threshold measured on the calibration corpus; documentation
    /// for humans, never read by the decision path.
    #[serde(default)]
    pub max_f1_threshold: Option<f32>,
    /// Auto-distinct floor and auto-duplicate ceiling around the judgeable
    /// gray band; documentation for humans, never read by the decision path.
    #[serde(default)]
    pub gray_zone: Option<[f32; 2]>,
    #[serde(default)]
    pub note: Option<String>,
}

impl Recipe {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| Error::Input(format!("{}: {e}", path.display())))?;
        let recipe: Recipe = serde_json::from_str(&text)
            .map_err(|e| Error::Input(format!("{}: {e}", path.display())))?;
        if let Some(temperature) = recipe.temperature {
            if temperature <= 0.0 {
                return Err(Error::Input(format!(
                    "{}: temperature must be positive, got {temperature}",
                    path.display()
                )));
            }
        }
        if let Some(threshold) = recipe.threshold {
            if !(0.0..=1.0).contains(&threshold) {
                return Err(Error::Input(format!(
                    "{}: threshold must be in [0, 1], got {threshold}",
                    path.display()
                )));
            }
        }
        if let Some([low, high]) = recipe.gray_zone {
            if !(0.0..=1.0).contains(&low) || !(0.0..=1.0).contains(&high) || low > high {
                return Err(Error::Input(format!(
                    "{}: gray_zone must be [low, high] in [0, 1] with low <= high, got [{low}, {high}]",
                    path.display()
                )));
            }
        }
        if let Some(max_f1) = recipe.max_f1_threshold {
            if !(0.0..=1.0).contains(&max_f1) {
                return Err(Error::Input(format!(
                    "{}: max_f1_threshold must be in [0, 1], got {max_f1}",
                    path.display()
                )));
            }
        }
        Ok(recipe)
    }
}
