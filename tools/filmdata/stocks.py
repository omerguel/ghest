"""Stock list: identity, process, pairing and the main data source per stock.

`source`: "sf:<profile>" = spektrafilm profile (CC BY-SA 4.0), "sheet" = our
own digitized datasheet tables in tools/filmdata/digitized/<id>/.
`base`: defaults; values from digitized datasheet facts override them.
"""

ACETATE_N = 1.48  # cellulose triacetate [V], science.md 1.11
ESTAR_N = 1.65  # PET [V]

ENDURA = "kodak_endura_premier"
FUJI_PAPER = "fujifilm_crystal_archive_typeii"
BW_PAPER = "ilford_multigrade_rc"


def S(id, name, maker, kind, process, iso, source, balance="D55", viewing="D50",
      dens=None, print_=None, thickness=None, n=ACETATE_N, ah="ahu", ah_d=1.0, **extra):
    if dens is None:
        dens = "Status_A" if kind in ("Reversal", "Print_Film", "Paper") else "Status_M"
    if kind in ("BW_Negative", "BW_Paper"):
        dens = "Visual"  # ISO 5-3 visual density (common.json densitometer "visual")
    return dict(id=id, name=name, maker=maker, kind=kind, process=process, iso=iso, source=source,
                balance_illuminant=balance, viewing_illuminant=viewing, densitometry=dens,
                default_print=print_ or "", base=dict(thickness_um=thickness, refractive_index=n,
                                                      antihalation=ah, ah_density=ah_d), **extra)


STOCKS = [
    # Colour negative, still
    S("kodak_portra_160", "Kodak Portra 160", "Kodak", "Negative", "C41", 160, "sf:kodak_portra_160", print_=ENDURA, thickness=127),
    S("kodak_portra_400", "Kodak Portra 400", "Kodak", "Negative", "C41", 400, "sf:kodak_portra_400", print_=ENDURA, thickness=127),
    S("kodak_portra_800", "Kodak Portra 800", "Kodak", "Negative", "C41", 800, "sf:kodak_portra_800", print_=ENDURA, thickness=127,
      push=[(1, "sf:kodak_portra_800_push1"), (2, "sf:kodak_portra_800_push2")]),
    S("kodak_ektar_100", "Kodak Ektar 100", "Kodak", "Negative", "C41", 100, "sf:kodak_ektar_100", print_=ENDURA, thickness=127),
    S("kodak_gold_200", "Kodak Gold 200", "Kodak", "Negative", "C41", 200, "sf:kodak_gold_200", print_=ENDURA, thickness=127),
    S("kodak_ultramax_400", "Kodak UltraMax 400", "Kodak", "Negative", "C41", 400, "sf:kodak_ultramax_400", print_=ENDURA, thickness=130, thickness_note="0.13 mm acetate as printed for Kodak 135 Portra, Ektar and Gold (same family; the UltraMax sheet prints none)"),
    S("fujifilm_pro_400h", "Fujifilm Pro 400H", "Fujifilm", "Negative", "C41", 400, "sf:fujifilm_pro_400h", print_=FUJI_PAPER, thickness=125, dmin_to_toe=True),
    S("fujifilm_superia_xtra_400", "Fujicolor Superia X-TRA 400", "Fujifilm", "Negative", "C41", 400, "sf:fujifilm_xtra_400", print_=FUJI_PAPER, thickness=125, dmin_to_toe=True),
    S("fujifilm_c200", "Fujicolor C200", "Fujifilm", "Negative", "C41", 200, "sf:fujifilm_c200", print_=FUJI_PAPER, thickness=125, dmin_to_toe=True),
    S("kodak_portra_400nc", "Kodak Portra 400NC", "Kodak", "Negative", "C41", 400, "sheet", print_=ENDURA, thickness=130,
      dye_from="sf:kodak_portra_400"),
    S("kodak_portra_400vc", "Kodak Portra 400VC", "Kodak", "Negative", "C41", 400, "sheet", print_=ENDURA, thickness=130,
      dye_from="sf:kodak_portra_400"),
    S("fujifilm_pro_160ns", "Fujifilm Pro 160NS", "Fujifilm", "Negative", "C41", 160, "sheet", print_=FUJI_PAPER, thickness=122,
      dye_from="sf:fujifilm_pro_400h", ah_strength="strong",
      thickness_note="122 um triacetate for 135 as printed on the Fujifilm Pro 400H / Pro 160S sheets (same family; the 160NS sheet lists 120/220 and sheet film only)"),
    # Colour negative, cine (ECN-2)
    S("kodak_vision3_50d_5203", "Kodak Vision3 50D 5203", "Kodak", "Negative", "ECN2", 50, "sf:kodak_vision3_50d", print_="kodak_2383", thickness=135, ah="remjet", ah_d=2.0, thickness_note="Kodak acetate base 0.135 mm (secondary source: photrio.com post 2996394; the Vision3 sheets print no thickness)"),
    S("kodak_vision3_250d_5207", "Kodak Vision3 250D 5207", "Kodak", "Negative", "ECN2", 250, "sf:kodak_vision3_250d", print_="kodak_2383", thickness=135, ah="remjet", ah_d=2.0, thickness_note="Kodak acetate base 0.135 mm (secondary source: photrio.com post 2996394; the Vision3 sheets print no thickness)"),
    S("kodak_vision3_200t_5213", "Kodak Vision3 200T 5213", "Kodak", "Negative", "ECN2", 200, "sf:kodak_vision3_200t", balance="3200K", print_="kodak_2383", thickness=135, ah="remjet", ah_d=2.0, thickness_note="Kodak acetate base 0.135 mm (secondary source: photrio.com post 2996394; the Vision3 sheets print no thickness)"),
    S("kodak_vision3_500t_5219", "Kodak Vision3 500T 5219", "Kodak", "Negative", "ECN2", 500, "sf:kodak_vision3_500t", balance="3200K", print_="kodak_2383", thickness=135, ah="remjet", ah_d=2.0, thickness_note="Kodak acetate base 0.135 mm (secondary source: photrio.com post 2996394; the Vision3 sheets print no thickness)"),
    S("cinestill_800t", "CineStill 800T", "CineStill", "Negative", "C41", 800, "sf:kodak_vision3_500t", balance="3200K", print_=ENDURA, thickness=135, ah="none", ah_d=0.0, thickness_note="Kodak acetate base 0.135 mm (secondary source: photrio.com post 2996394; the Vision3 sheets print no thickness)",
      derived_from="kodak_vision3_500t_5219"),
    # Reversal
    S("kodak_ektachrome_e100", "Kodak Ektachrome E100", "Kodak", "Reversal", "E6", 100, "sf:kodak_ektachrome_100", thickness=130, thickness_note="0.13 mm acetate as printed for Kodak 135 still films (the E100 sheet prints none)"),
    S("fujifilm_provia_100f", "Fujichrome Provia 100F", "Fujifilm", "Reversal", "E6", 100, "sf:fujifilm_provia_100f", thickness=127),
    S("kodak_kodachrome_64", "Kodak Kodachrome 64", "Kodak", "Reversal", "K14", 64, "sf:kodak_kodachrome_64", thickness=130,
      ah="remjet", ah_d=2.0, thickness_note="0.13 mm acetate as for Kodak 135 still films (assumed; E-55 prints none)",
      ah_note="rem-jet backing: Process K-14 starts with backing removal (Kodak Z-50); the spektrafilm profile tag says 'weak'"),
    S("fujifilm_velvia_50", "Fujichrome Velvia 50", "Fujifilm", "Reversal", "E6", 50, "sheet", thickness=127),
    # Black and white negative
    S("kodak_tri_x_400", "Kodak Tri-X 400", "Kodak", "BW_Negative", "BW", 400, "sheet", print_=BW_PAPER, thickness=114, ah="gray", ah_d=0.3),
    S("ilford_hp5_plus", "Ilford HP5 Plus", "Ilford", "BW_Negative", "BW", 400, "sheet", print_=BW_PAPER, thickness=125, ah="ahu", ah_d=0.5),
    S("kodak_tmax_100", "Kodak T-Max 100", "Kodak", "BW_Negative", "BW", 100, "sheet", print_=BW_PAPER, thickness=114, ah="ahu", ah_d=0.5),
    S("kodak_tmax_400", "Kodak T-Max 400", "Kodak", "BW_Negative", "BW", 400, "sheet", print_=BW_PAPER, thickness=114, ah="ahu", ah_d=0.5),
    S("ilford_delta_3200", "Ilford Delta 3200", "Ilford", "BW_Negative", "BW", 3200, "sheet", print_=BW_PAPER, thickness=125, ah="ahu", ah_d=0.5),
    S("ilford_xp2_super", "Ilford XP2 Super", "Ilford", "BW_Negative", "C41", 400, "sheet", print_=BW_PAPER, thickness=125, ah="ahu", ah_d=0.5),
    # Print film (viewing: xenon projector)
    S("kodak_2383", "Kodak Vision 2383", "Kodak", "Print_Film", "ECP2", 0, "sf:kodak_2383", balance="enlarger", viewing="xenon", thickness=120, n=ESTAR_N, ah="ahu", ah_d=1.0),
    S("kodak_2393", "Kodak Vision Premier 2393", "Kodak", "Print_Film", "ECP2", 0, "sf:kodak_2393", balance="enlarger", viewing="xenon", thickness=120, n=ESTAR_N, ah="ahu", ah_d=1.0),
    S("fujifilm_eterna_cp_3513di", "Fujifilm Eterna-CP 3513DI", "Fujifilm", "Print_Film", "ECP2", 0, "sheet", balance="enlarger", viewing="xenon", thickness=120, n=ESTAR_N, ah="ahu", ah_d=1.0,
      optional=True, unshift={"G": 1.0, "B": 2.0}),
    # Colour paper (viewing: D50)
    S("kodak_endura_premier", "Kodak Endura Premier", "Kodak", "Paper", "RA4", 0, "sf:kodak_endura_premier", balance="enlarger", ah="none", ah_d=0.0, thickness=0),
    S("fujifilm_crystal_archive_typeii", "Fujicolor Crystal Archive Type II", "Fujifilm", "Paper", "RA4", 0, "sf:fujifilm_crystal_archive_typeii", balance="enlarger", ah="none", ah_d=0.0, thickness=0),
    S("kodak_ektacolor_edge", "Kodak Ektacolor Edge", "Kodak", "Paper", "RA4", 0, "sf:kodak_ektacolor_edge", balance="enlarger", ah="none", ah_d=0.0, thickness=0),
    # B&W paper
    S("ilford_multigrade_rc", "Ilford Multigrade RC Deluxe", "Ilford", "BW_Paper", "BW", 0, "sheet", balance="enlarger", ah="none", ah_d=0.0, thickness=0),
    S("ilford_multigrade_fb_warmtone", "Ilford Multigrade FB Warmtone", "Ilford", "BW_Paper", "BW", 0, "sheet", balance="enlarger", ah="none", ah_d=0.0, thickness=0),
]

BY_ID = {s["id"]: s for s in STOCKS}
