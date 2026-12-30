#[path = "gpulab.rs"]
#[allow(dead_code)]
mod lab;
fn main() {
    for name in std::env::args().nth(1).unwrap().split(',') {
        let (g, _) = lab::spot(name);
        println!("== {name}");
        postflop_solver::gpu::vram_required(&g, &Default::default()).unwrap();
    }
}
