mod common;
mod frames;
mod image_output;
mod mosaic;
mod stitch;
mod topology_common;

use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(
    name = "finger-bio",
    about = "Fingerprint patch matching and FT9201 research tools"
)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Simulate partial-sensor enrollment from one full fingerprint image.
    MosaicSim(mosaic::MosaicSimArgs),
    /// Run mosaic simulation for several identities and seeds.
    MosaicBatch(mosaic::MosaicBatchArgs),
    /// Run deterministic mosaic regression benchmark cases.
    MosaicBenchmark(mosaic::MosaicBenchmarkArgs),
    /// Compare deterministic mosaic benchmark output against a baseline.
    MosaicBaselineCompare(mosaic::MosaicBaselineCompareArgs),
    /// Greedily stitch real captured 64x80 frames into a diagnostic mosaic.
    FrameStitch(frames::FrameStitchArgs),
    /// Evaluate topology extraction against coordinate-based expectations.
    TopologyEval(frames::TopologyEvalArgs),
    /// Verify captured probe frames against a descriptor-only enrollment template.
    FrameVerify(frames::FrameVerifyArgs),
    /// Analyze real captured 64x80 frames as an enrollment coverage sequence.
    CoverageAnalyze(frames::CoverageAnalyzeArgs),
    /// Print or write the default stitching parameter TOML.
    DefaultStitchConfig(stitch::DefaultStitchConfigArgs),
}

fn main() {
    let result = match Cli::parse().command {
        Command::MosaicSim(arguments) => mosaic::run_sim_command(&arguments),
        Command::MosaicBatch(arguments) => mosaic::run_batch_command(&arguments),
        Command::MosaicBenchmark(arguments) => mosaic::run_benchmark_command(&arguments),
        Command::MosaicBaselineCompare(arguments) => {
            mosaic::run_baseline_compare_command(&arguments)
        }
        Command::FrameStitch(arguments) => frames::run_frame_stitch_command(&arguments),
        Command::TopologyEval(arguments) => frames::run_topology_eval_command(&arguments),
        Command::FrameVerify(arguments) => frames::run_frame_verify_command(&arguments),
        Command::CoverageAnalyze(arguments) => frames::run_coverage_analyze_command(&arguments),
        Command::DefaultStitchConfig(arguments) => stitch::run_default_config_command(&arguments),
    };
    if let Err(error) = result {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
