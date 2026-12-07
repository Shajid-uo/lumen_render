//! Lumen: a small CPU path tracer.

mod bvh;
mod camera;
mod image;
mod integrator;
mod material;
mod obj;
mod prim;
mod ray;
mod rng;
mod scene;
mod scenes;
mod vec;

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use rayon::prelude::*;

use crate::camera::Camera;
use crate::image::{Image, Tonemap};
use crate::integrator::Integrator;
use crate::rng::Rng;
use crate::scene::Scene;
use crate::vec::Color;

struct Args {
    scene: String,
    obj: Option<String>,
    obj_mat: String,
    width: usize,
    height: usize,
    spp: usize,
    depth: u32,
    threads: usize,
    out: String,
    exposure: f32,
    tonemap: Tonemap,
    fov: Option<f32>,
    aperture: f32,
    focus: Option<f32>,
    seed: u64,
    nee: bool,
    clamp: f32,
}

const USAGE: &str = "\
lumen - a CPU path tracer

USAGE:
    lumen [OPTIONS]

OPTIONS:
    --scene <name>       cornell (default), spheres or obj
    --obj <path>         OBJ file to render (implies --scene obj)
    --obj-mat <name>     Force one material for the mesh:
                         diffuse | metal | gold | glass | coat
    --width <n>          Image width in pixels (default 800)
    --height <n>         Image height in pixels (default 600)
    --spp <n>            Samples per pixel (default 64)
    --depth <n>          Maximum number of bounces (default 8)
    --threads <n>        Worker threads (default: all cores)
    --out <path>         Output PNG (default lumen.png)
    --exposure <f>       Exposure multiplier (default 1.0)
    --tonemap <name>     linear | reinhard | aces (default aces)
    --fov <deg>          Vertical field of view override
    --aperture <f>       Lens radius for depth of field (default 0)
    --focus <f>          Focus distance (default: distance to target)
    --clamp <f>          Clamp per-sample radiance (default 0 = off)
    --seed <n>           Random seed (default 1)
    --no-nee             Disable next-event estimation
    -h, --help           Show this help
";

fn parse_args() -> Result<Args, String> {
    let mut a = Args {
        scene: "cornell".to_string(),
        obj: None,
        obj_mat: String::new(),
        width: 800,
        height: 600,
        spp: 64,
        depth: 8,
        threads: 0,
        out: "lumen.png".to_string(),
        exposure: 1.0,
        tonemap: Tonemap::Aces,
        fov: None,
        aperture: 0.0,
        focus: None,
        seed: 1,
        nee: true,
        clamp: 0.0,
    };
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let mut i = 0;
    while i < argv.len() {
        let flag = argv[i].as_str();
        let mut value = |what: &str| -> Result<String, String> {
            i += 1;
            argv.get(i)
                .cloned()
                .ok_or_else(|| format!("{flag} needs {what}"))
        };
        let num = |s: String, what: &str| -> Result<f64, String> {
            s.parse::<f64>()
                .map_err(|_| format!("{flag}: '{s}' is not {what}"))
        };
        match flag {
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            "--scene" => a.scene = value("a scene name")?,
            "--obj" => {
                a.obj = Some(value("a file path")?);
                a.scene = "obj".to_string();
            }
            "--obj-mat" => a.obj_mat = value("a material name")?,
            "--width" => a.width = num(value("a number")?, "an integer")? as usize,
            "--height" => a.height = num(value("a number")?, "an integer")? as usize,
            "--spp" => a.spp = num(value("a number")?, "an integer")? as usize,
            "--depth" => a.depth = num(value("a number")?, "an integer")? as u32,
            "--threads" => a.threads = num(value("a number")?, "an integer")? as usize,
            "--out" => a.out = value("a file path")?,
            "--exposure" => a.exposure = num(value("a number")?, "a number")? as f32,
            "--tonemap" => {
                let s = value("a tone mapping name")?;
                a.tonemap = Tonemap::parse(&s).ok_or_else(|| format!("unknown tonemap '{s}'"))?;
            }
            "--fov" => a.fov = Some(num(value("a number")?, "a number")? as f32),
            "--aperture" => a.aperture = num(value("a number")?, "a number")? as f32,
            "--focus" => a.focus = Some(num(value("a number")?, "a number")? as f32),
            "--clamp" => a.clamp = num(value("a number")?, "a number")? as f32,
            "--seed" => a.seed = num(value("a number")?, "an integer")? as u64,
            "--no-nee" => a.nee = false,
            other => return Err(format!("unknown option '{other}'\n\n{USAGE}")),
        }
        i += 1;
    }
    if a.width == 0 || a.height == 0 || a.spp == 0 {
        return Err("width, height and spp must be at least 1".to_string());
    }
    Ok(a)
}

fn build_scene(a: &Args) -> Result<(Scene, Camera), String> {
    let aspect = a.width as f32 / a.height as f32;
    let (scene, mut camera) = match a.scene.as_str() {
        "cornell" => scenes::cornell(aspect),
        "spheres" => scenes::spheres(aspect),
        "obj" => {
            let path = a
                .obj
                .as_deref()
                .ok_or("--scene obj needs --obj <path>")?;
            let mut mesh = obj::load(path)?;
            if mesh.tris.is_empty() {
                return Err(format!("{path} contains no triangles"));
            }
            mesh.normalize();
            mesh.rotate_y(0.5, vec::Vec3::ZERO);
            mesh.translate(vec::Vec3::new(0.0, 1.0, 0.0));
            scenes::obj_scene(&mesh, aspect, &a.obj_mat)
        }
        other => return Err(format!("unknown scene '{other}'")),
    };
    if let Some(fov) = a.fov {
        camera.tan_half_fov = (fov.to_radians() * 0.5).tan();
    }
    if a.aperture > 0.0 {
        camera.aperture = a.aperture;
        if let Some(f) = a.focus {
            camera.focus_dist = f;
        }
    }
    Ok((scene, camera))
}

fn render(scene: &Scene, camera: &Camera, a: &Args, integrator: &Integrator) -> Image {
    let (w, h) = (a.width, a.height);
    let mut img = Image::new(w, h);
    let done = AtomicUsize::new(0);
    let inv_spp = 1.0 / a.spp as f32;
    img.data
        .par_chunks_mut(w)
        .enumerate()
        .for_each(|(y, row)| {
            for (x, px) in row.iter_mut().enumerate() {
                let mut acc = Color::ZERO;
                for s in 0..a.spp {
                    let pixel = (y * w + x) as u64;
                    let seed = a
                        .seed
                        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                        .wrapping_add(pixel.wrapping_mul(0xD1B5_4A32_D192_ED03));
                    let mut rng = Rng::new(seed, s as u64 + 1);
                    let u = (x as f32 + rng.next_f32()) / w as f32;
                    let v = (y as f32 + rng.next_f32()) / h as f32;
                    acc += integrator.radiance(scene, camera.ray(u, v, &mut rng), &mut rng);
                }
                *px = acc * inv_spp;
            }
            let n = done.fetch_add(1, Ordering::Relaxed) + 1;
            if n % 20 == 0 || n == h {
                eprint!("\r  {n}/{h} rows");
            }
        });
    eprintln!();
    img
}

fn run() -> Result<(), String> {
    let a = parse_args()?;
    if a.threads > 0 {
        rayon::ThreadPoolBuilder::new()
            .num_threads(a.threads)
            .build_global()
            .map_err(|e| format!("cannot start {} threads: {e}", a.threads))?;
    }
    let (scene, camera) = build_scene(&a)?;
    let stats = scene.bvh.stats();
    println!(
        "scene '{}': {} primitives, {} materials, {} lights",
        a.scene,
        scene.prims.len(),
        scene.materials.len(),
        scene.light_count()
    );
    println!(
        "bvh: {} nodes, {} leaves, depth {}",
        stats.nodes, stats.leaves, stats.max_depth
    );
    println!(
        "render {}x{} @ {} spp, {} bounces, nee {}",
        a.width,
        a.height,
        a.spp,
        a.depth,
        if a.nee { "on" } else { "off" }
    );

    let integrator = Integrator {
        max_depth: a.depth,
        nee: a.nee,
        rr_start: 3,
        clamp: a.clamp,
    };
    let start = Instant::now();
    let img = render(&scene, &camera, &a, &integrator);
    let secs = start.elapsed().as_secs_f64();
    println!(
        "done in {:.2}s ({:.2} M samples/s)",
        secs,
        (a.width * a.height * a.spp) as f64 / secs / 1e6
    );
    img.save_png(&a.out, a.exposure, a.tonemap)?;
    println!("wrote {}", a.out);
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
