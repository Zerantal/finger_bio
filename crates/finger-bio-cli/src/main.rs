mod mosaic;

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
}

fn main() {
    let result = match Cli::parse().command {
        Command::MosaicSim(arguments) => mosaic::run_sim_command(&arguments),
        Command::MosaicBatch(arguments) => mosaic::run_batch_command(&arguments),
    };
    if let Err(error) = result {
        eprintln!("error: {error}");
        std::process::exit(1);
    }
}
