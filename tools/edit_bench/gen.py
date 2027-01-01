# Writes offscreen drag scripts for the edit bench (see README.md): one per
# group, each control swept over its range in 60 frames, then 100 frames
# after the release (debounced save, thumbnail).

import os, sys
OUT = os.environ.get("OUT", "/tmp/ghest_bench")
os.makedirs(OUT, exist_ok=True)
# name, field, lo, hi, default
DEV = [
 ("temp","temperature",3000,9000,0),("tint","tint",-60,60,0),
 ("exposure","exposure",-2,2,0),("contrast","contrast",-100,100,0),("highlights","highlights",-100,100,0),
 ("shadows","shadows",-100,100,0),("whites","whites",-100,100,0),("blacks","blacks",-100,100,0),
 ("texture","texture",-100,100,0),("clarity","clarity",-100,100,0),("dehaze","dehaze",-100,100,0),
 ("vibrance","vibrance",-100,100,0),("saturation","saturation",-100,100,0),
 ("curve","curve_rgb.points.1.y",1,0.6,1),
 ("hsl_hue","hsl.Orange.hue",-100,100,0),("hsl_sat","hsl.Blue.saturation",-100,100,0),("hsl_lum","hsl.Green.luminance",-100,100,0),
 ("grade_sat","grade_shadows.saturation",0,100,0),("grade_hue","grade_highlights.hue",0,360,0),("grade_blend","grade_blending",0,100,50),("grade_bal","grade_balance",-100,100,0),
 ("sharpen","sharpen_amount",0,150,40),("sharp_radius","sharpen_radius",0.5,3,1),("sharp_detail","sharpen_detail",0,100,25),("sharp_mask","sharpen_masking",0,100,0),
 ("nr_lum","nr_luminance",0,100,0),("nr_color","nr_color",0,100,25),
 ("vignette","vignette_amount",-100,100,0),("vig_mid","vignette_midpoint",0,100,50),
 ("grain","grain_amount",0,100,0),("grain_size","grain_size",0,100,25),
]
FILM = [
 ("f_exposure","film.exposure",-2,2,0),("f_push","film.push",-1,2,0),("f_contrast","film.contrast",0.5,1.5,1),
 ("f_interlayer","film.interlayer",0,2,1),("f_inhib_radius","film.inhibitor_radius",0.25,5,1),
 ("f_acutance","film.acutance",0,2,1),("f_acu_radius","film.acutance_radius",0.25,5,1),("f_sharpness","film.sharpness",0,2,1),
 ("f_halation","film.halation",0,4,1),("f_hal_radius","film.halation_radius",0.5,3,1),("f_hal_color","film.halation_color.0",0,2,1),
 ("f_boost","film.highlight_boost",0,6,0),("f_scatter","film.scatter",0,3,1),("f_bloom","film.bloom",0,2,0),("f_vignette","film.vignette",-100,100,0),
 ("f_grain","film.grain",0,3,1),("f_grain_size","film.grain_size",0.5,2,1),("f_grain_soft","film.grain_softness",0,2,1),
 ("f_grain_rough","film.grain_roughness",-1,1,0),("f_grain_color","film.grain_color",0,1,1),("f_grain_rgb","film.grain_rgb.1",0,2,1),
 ("f_bleach","film.bleach_bypass",0,1,0),
 ("f_lights","film.printer_lights.0",15,35,25),("f_print_exp","film.print_exposure",-2,2,0),("f_print_contrast","film.print_contrast",0.5,1.5,1),
 ("f_preflash","film.preflash",0,0.05,0),("f_paper_black","film.paper_black",0.5,1,1),("f_flare","film.flare",0,4,1),
 ("f_neutralize","film.neutralize_amount",0,1,0),("f_auto_bal","film.auto_balance",0,1,1),
 ("f_format","film.format",0,11,0),("f_balance","film.balance",0,1,0),("f_viewing","film.viewing_light",0,4,0),
 ("f_border","film.border",0,4,0),("f_display","film.display",0,1,0),
]
FILM_SCAN = [("s_scanner","film.scanner",0,3,0),("s_auto_bal","film.auto_balance",0,1,1),("s_exposure","film.exposure",-2,2,0),("s_contrast","film.contrast",0.5,1.5,1),("s_push","film.push",-1,2,0)]
DEV_FILM = [c for c in DEV if c[0] in ("temp","tint","exposure","contrast","highlights","shadows","whites","blacks","texture","clarity","dehaze","curve","hsl_hue","grade_sat","sharpen","nr_lum","vignette")]
SLIDE = [("v_exposure","film.exposure",-2,2,0),("v_interlayer","film.interlayer",0,2,1),("v_balance","film.balance",0,1,0),("v_viewing","film.viewing_light",0,4,0)]
BW = [("b_grade","film.bw_grade",0,5,2),("b_print_exp","film.print_exposure",-2,2,0),("b_exposure","film.exposure",-2,2,0)]

def block(out, controls, prefix="", steps=60, settle=100):
    for name, f, lo, hi, d in controls:
        out.append(f"mark {prefix}{name}")
        out.append(f"sweep {f} {lo} {hi} {steps}")
        out.append(f"mark {prefix}{name}/rel")
        out.append(f"frames {settle}")
        out.append("mark")
        out.append(f"sweep {f} {d} {d} 1")
        out.append("frames 3")

def write(name, body):
    open(f"{OUT}/{name}.txt","w").write("\n".join(["wait 60","reset","frames 30"]+body+["mark","wait 20"])+"\n")

sel = sys.argv[1:] or ["dev","film","scan","devfilm","slide","bw"]
if "dev" in sel:
    o=[]; block(o, DEV); write("dev", o)
if "film" in sel:
    o=["film on","wait 30","frames 30"]; block(o, FILM); write("film", o)
if "devfilm" in sel:
    o=["film on","wait 30","frames 30"]; block(o, DEV_FILM, "F+"); write("devfilm", o)
if "scan" in sel:
    o=["film on","film scan","wait 30","frames 30"]; block(o, FILM_SCAN); write("scan", o)
if "slide" in sel:
    o=["film fujifilm_provia_100f","wait 30","frames 30"]; block(o, SLIDE); write("slide", o)
if "bw" in sel:
    o=["film ilford_hp5_plus","wait 30","frames 30"]; block(o, BW); write("bw", o)
