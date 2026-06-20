use finger_bio_core::FT9201_IMAGE_DIMENSIONS;
use ft9201_protocol::{USB_PRODUCT_ID, USB_VENDOR_ID};

fn main() {
    println!(
        "finger-bio Rust migration scaffold: FT9201 {:04x}:{:04x}, {}x{}",
        USB_VENDOR_ID,
        USB_PRODUCT_ID,
        FT9201_IMAGE_DIMENSIONS.width,
        FT9201_IMAGE_DIMENSIONS.height
    );
}
