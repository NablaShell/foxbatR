// Temporary diagnostic: print aHash bits for every reference frame so they
// can be compared against the Python reference implementation.
use anima_runner::matcher;

fn main() {
    let path = std::env::args()
        .nth(1)
        .expect("usage: hashdump <pack.mdaa>");
    let raw = anima_runner::mdaa::load_mdaa(&path).expect("load pack");
    for (ri, clip) in raw.clips.iter().enumerate() {
        let Some(clip) = clip else { continue };
        for (fi, frame) in clip.frames.iter().enumerate() {
            let feat = matcher::features(&frame.data, frame.w, frame.h);
            println!("{ri} {fi} {:016x}", feat.ahash);
        }
    }
}
