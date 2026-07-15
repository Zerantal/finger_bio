use std::path::Path;

use crate::frames::{
    FrameInput, TopologyFeatureSource, write_descriptor_flow_markdown,
    write_descriptor_index_markdown, write_frame_feature_visualizations,
};

use super::{AppResult, MosaicOptions, MosaicPatch};

pub(super) fn write_mosaic_feature_visualizations(
    patches: &[MosaicPatch],
    output: &Path,
    options: &MosaicOptions,
) -> AppResult<()> {
    let topology_feature_source = if options.use_legacy_topology {
        TopologyFeatureSource::Legacy
    } else {
        TopologyFeatureSource::RidgeMap
    };
    let mut galleries = Vec::with_capacity(patches.len());
    for patch in patches {
        let frame = frame_input_from_mosaic_patch(patch);
        galleries.push(write_frame_feature_visualizations(
            &frame,
            &patch.raw.name,
            output,
            options.depth_band_visuals,
            topology_feature_source,
        )?);
    }
    write_descriptor_index_markdown(output, &galleries)?;
    write_descriptor_flow_markdown(output, &galleries)?;
    Ok(())
}

fn frame_input_from_mosaic_patch(patch: &MosaicPatch) -> FrameInput {
    FrameInput {
        path: patch.raw.source_path.clone(),
        raw: patch.raw.image.clone(),
        normalized: patch.normalized.clone(),
        gabor: patch.gabor_visual.clone(),
        topology_gabor: patch.enhanced.clone(),
        foreground: patch.foreground.clone(),
        features: patch.features.clone(),
        topology_binary: patch.topology_binary.clone(),
        topology_binary_cleaned: patch.topology_binary_cleaned.clone(),
        topology_uncertainty: patch.topology_uncertainty.clone(),
        topology_raw_skeleton_high_res: patch.topology_raw_skeleton_high_res.clone(),
        topology_skeleton: patch.topology_skeleton.clone(),
        topology_effective_adjacency_edges_high_res: patch
            .topology_effective_adjacency_edges_high_res
            .clone(),
        topology_ridge_map: patch.topology_ridge_map.clone(),
        topology_junction_candidates: patch.topology_junction_candidates.clone(),
        topology_junction_rejections: patch.topology_junction_rejections.clone(),
        topology_trace_mask: patch.topology_trace_mask.clone(),
        topology_trace_junction_candidates: patch.topology_trace_junction_candidates.clone(),
        topology_endpoints: patch.topology_endpoints.clone(),
        ridgemap_topology: patch.ridgemap_topology.clone(),
        ridgemap_endpoints: patch.ridgemap_topology_endpoints.clone(),
        ridgemap_topology_diagnostics: patch.ridgemap_topology_diagnostics.clone(),
        ridgemap_soft_topology: patch.ridgemap_topology_soft.clone(),
        topology_soft: patch.topology_soft.clone(),
        topology: patch.topology.clone(),
        topology_orientation: patch.topology_orientation.clone(),
        topology_coherence: patch.topology_coherence.clone(),
        foreground_coverage: patch.foreground_coverage,
    }
}
