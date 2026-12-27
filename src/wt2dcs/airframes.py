"""DCS targets: EDM file name (searched under the game folder), livery folder(s), stock livery folders, WT models that fit."""
import glob, os
from .paths import DCS, MODS
A = lambda edm, unit, liv, wt, **k: dict(edm=edm, unit=unit if isinstance(unit, list) else [unit], stock=liv if isinstance(liv, list) else [liv], wt=wt.split(), **k)
GROOVES = [[f"hb_f14_ext_0{n}", rf"^Object27{o}$", "top", None, "lighter"] for n, o in ((3, 15), (4, 13))]  # the F-14B's grooves along the back: hairlines in War Thunder
AIRFRAMES = {
 "f15ex": A("F-15EX.edm", "F-15EX", "F-15EX", "f_15ex f_15ia f_15e", mod="F-15EX V3", fit_not="fuel_tank"),
 "su35": A("su-35s.edm", "Su-35S", "Su-35S", "su_35s", stock_nozzles=True, mod="Su-35_EFM_V2.0.59b_CWS"),
 "su33": A("su-33.edm", "su-33", "su-33", "su_33 j_15t", stock_nozzles=True, flat=[["su33_tex02", [.32, .195, .39, .275], "bottom"]]), "su27": A("su-27.edm", "su-27", "su-27", "su_27 j_11 j_11a su_27sm su_33", stock_nozzles=True, racks=r"^Object80[09] "), "j11a": A("J-11A_lod0.edm", "J-11A", "J-11A", "j_11a su_27 j_11 su_33", stock_nozzles=True, racks=r"^Object80[09] "),
 "f15c": A("f-15.edm", "F-15C", "f-15c", "f_15c_msip2 f_15j f_15c_golden_eagle", racks=r"^Box(778|02) "), "f16c": A("F-16C_bl50.edm", "F-16C_50", "F-16C_50", "f_16c_block_50", stock_nozzles=True, racks=r"^Object1093499671 "), "fa18c": A("fa-18c.edm", "FA-18C_hornet", "FA-18C_hornet", "fa_18c_late fa_18c_early", align=".2", racks=r"^Object1093498489 "),
 "m2000c": A("M-2000c.edm", "M-2000C", "M-2000C", "mirage_2000c_s5 mirage_2000c_s4"), "p51d30": A("P-51D-30-NA.edm", ["P-51D-30-NA"], "P-51D", "p_51d_20_na p_51d_5"), "p51d25": A("P-51D-25-NA.edm", ["P-51D"], "P-51D", "p_51d_20_na p_51d_5"),
 "f104g": A("F-104G.EDM", "F-104G", "F-104G", "f_104g f_104g_belgium f_104g_italy f_104s f_104j"), "a10a": A("A-10.EDM", "A-10A", "A-10A", "a_10a_late a_10a_early", align=".2", stock_objects=r"Kompr?es", racks=r" @(148|570)$"), "a10c": A("A-10.EDM", "A-10C", "A-10C", "a_10c a_10a_late", align=".2", stock_objects=r"Kompr?es", racks=r" @(148|570)$"), "a10c2": A("A-10CII_L00.EDM", "A-10C_2", "A-10CII", "a_10c", align=".2", stock_objects=r"Kompr?es"),
 "av8b": A("AV8BNA.edm", "AV8BNA", "AV8BNA", "av_8b_na av_8b_plus", plain_objects=r"^Strakes", racks=r"\bAV8B8$"), "f15e": A("F-15E_Suite4.EDM", "F-15ESE", "F-15ESE", "f_15e"),
 "f14a": A("F-14A-135-GR.edm", "F-14A-135-GR", "F-14A-135-GR", "f_14a_early", align=".3", inside=r"^blind", align_from="f14ae"), "f14ae": A("F-14A-135-GR.edm", "F-14A-135-GR-Early", "F-14A-135-GR-Early", "f_14a_early", align=".3", inside=r"^blind"), "f14a95": A("F-14A-135-GR.edm", "F-14A-95-GR", "F-14A-95-GR", "f_14a_early f_14a_iriaf", align=".3", inside=r"^blind", align_from="f14ae"),
 "f14b": A("f-14b.edm", "f-14b", "f-14b", "f_14b", align=".3", inside=r"^blind", flat=GROOVES), "f14bu": A("F-14BU.edm", "f-14bu", "f-14bu", "f_14b", align=".3", inside=r"^blind", flat=GROOVES),
 "la7": A("La-7_lod_0.edm", "La-7", "La-7", "la_7 la_7b_20"), "ah64d": A("ah-64d_bl2.edm", "AH-64D_BLK_II", "AH-64D_BLK_II", "ah_64e ah_64d_usa", stock_objects=r"@604$", stock_tip=(r"^AH-64D_wing_[LR]$", 2.39)),
 "mig29a": A("mig-29.edm", "MiG-29A", "mig-29a", "mig_29_9_12", stock_nozzles=True), "mig29g": A("mig-29g.edm", "MiG-29G", "mig-29g", "mig_29_9_12g mig_29_9_12", stock_nozzles=True), "mig29s": A("mig-29c.edm", "MiG-29S", "mig-29s", "mig_29_9_13", stock_nozzles=True), "mig29ff": A("mig-29-fulcrum.edm", "MiG-29-Fulcrum", "MiG-29-Fulcrum", "mig_29_9_12", stock_nozzles=True),
 "f5e": A("f-5e3_lod_00.edm", "F-5E-3", "F-5E-3", "f_5e f_5e_aidc"), "f5efc": A("f-5e3_fc_lod_00.edm", "F-5E-3_FC", "F-5E-3", "f_5e"), "f4e": A("HB_F-4E.edm", "F-4E-45MC", "F-4E-45MC", "f_4e", align=".3", stock_nozzles=True, nozzle_aft=.32, nozzle_tex="engine"),
 "ka50": A("Ka-50.EDM", "Ka-50", "ka-50", "ka_50"), "ka50_3": A("Ka-50_3.EDM", "Ka-50_3", "Ka-50_3", "ka_50"),
 "f1ce": A("Mirage-F1.EDM", ["Mirage-F1CE", "Mirage-F1EE", "Mirage-F1C", "Mirage-F1C-200"], ["Mirage-F1CE", "Mirage-F1EE", "Mirage-F1C"], "mirage_f1c mirage_f1c_200 mirage_f1ct", align=".3"), "f1be": A("Mirage-F1B.EDM", "Mirage-F1BE", "Mirage-F1BE", "mirage_f1c", align=".3"),
 "jf17": A("JF-17_lod0.edm", "JF-17", "JF-17", "jf_17", align=".2"), "bf109k4": A("Bf-109K-4.EDM", "Bf-109K-4", "Bf-109K-4", "bf_109k_4", tint=[["bf_109k_4_dif", r"^Blade[012]$", [38, 36, 34]]]), "fw190d9": A("FW-190.EDM", "FW-190D9", "FW-190D9", "fw_190d_9", align=".2"), "fw190a8": A("fw190a-8_lod_0.edm", "FW-190A8", "FW-190A8", "fw_190a_8", align=".2", plain_objects=r"^Fw190A-8_BombRack", plain_light=.55),
 "spit9": A("SpitfireIXc.EDM", "SpitfireLFMkIX", "SpitfireLFMkIX", "spitfire_mk9c spitfire_mk9c_4cannons"), "spit9cw": A("SpitfireIXc_CW.EDM", "SpitfireLFMkIXCW", "SpitfireLFMkIXCW", "spitfire_lf_mk9c_cw_greece spitfire_mk9c"),
 "mig15bis": A("MiG_15bis.EDM", "MiG-15bis", "MiG-15bis", "mig_15bis_ns23 mig_15bis_nr23 mig_15bis_ish"), "mig15fc": A("MiG_15bis_FC.EDM", "MiG-15bis_FC", "MiG-15bis", "mig_15bis_ns23 mig_15bis_ish"), "f86f": A("f-86f.EDM", "F-86F Sabre", "f-86f sabre", "f_86f35 f_86f40 f_86f2"), "f86fc": A("f-86f_fc.EDM", "F-86F_FC", "f-86f sabre", "f_86f35 f_86f40 f_86f2"),
 "su25": A("su-25_lod_0.edm", "Su-25", "Su-25", "su_25"), "su25t": A("su-25t.edm", "Su-25T", "su-25t", "su_25t"),
 "ajs37": A("AJS37.EDM", "AJS37", "AJS37", "saab_ajs37 saab_aj37"), "f100d": A("F-100D.edm", "F-100D", "F-100D", "f_100d"), "f4u1d": A("F4U-1D.edm", "F4U-1D", "F4U-1D", "f4u_1d f4u_1a"), "f4u1dcw": A("F4U-1D_CW.edm", "F4U-1D_CW", "F4U-1D_CW", "corsair_fmk2 f4u_1d"),
 "i16": A("I-16.EDM", "I-16", "I-16", "i_16_type_28 i_16_type_24", stock_objects=r"^(Object1(48|49|50)|Box001)$"), "l39c": A("L-39_C.EDM", "L-39C", "L-39C", "l_39za"), "l39za": A("L-39_ZA.EDM", "L-39ZA", "L-39ZA", "l_39za"), "mi24p": A("mi-24p.edm", "Mi-24P", "Mi-24P", "mi_24p mi_24v", align=".2", stock_objects=r"^Object20154(4280[49]|42815|42822|42829|430[1-3]\d|4304[01]|4318[012])$"), "mi8": A("MI-8MT_lod0.EDM", "Mi-8MT", "mi-8mt", "mi_8tv mi_8amtsh"),
 "mig19p": A("MiG_19P.edm", "MiG-19P", "MiG-19P", "mig_19pt mig_19s"), "mig21": A("MiG-21Bis.edm", "MiG-21Bis", "MiG-21Bis", "mig_21_bis mig_21_bis_sau"), "mosquito": A("MosquitoFBMkVI_lod00.edm", "MosquitoFBMkVI", "MosquitoFBMkVI", "mosquito_fb_mk6"), "p47d": A("P-47D_LOD0.edm", "P-47D-30", "P-47D-30", "p_47d_28 p_47d"),
 "sa342m": A("sa342M.edm", "SA342M", "SA342M", "sa_342m", align=".2"), "sa342l": A("sa342l.edm", "SA342L", "SA342L", "sa_342m", align=".2"), "sa342g": A("sa342minigun.edm", "SA342Minigun", "SA342Minigun", "sa_342m", align=".2", flat=[["sa342_camou_adt_8", [0, 0, 1, .105], "near"]]), "sa342s": A("sa342mistral.edm", "SA342Mistral", "SA342Mistral", "sa_342m", align=".2", flat=[["sa342_camou_adt_8", [0, 0, 1, .105], "near"]]),
 "tf51d": A("TF-51D.EDM", "TF-51D", "TF-51D", "p_51d_20_na p_51d_5"), "uh1h": A("ab-212.edm", "UH-1H", "uh-1h", "uh_1d"), "oh58d": A("oh58d.edm", "OH58D", "OH58D", "oh_58d", align=".2"),
}
_IDX = None
def _idx():
    global _IDX
    if _IDX is None:
        _IDX = {}
        for r in ("CoreMods", "Mods", "Bazar/World/Shapes"):
            for d, _, fs in os.walk(f"{DCS}/{r}"):
                for f in fs:
                    if f.lower().endswith(".edm"): _IDX.setdefault(f.lower(), f"{d}/{f}".replace("\\", "/"))
    return _IDX
def mod(ac): m = AIRFRAMES[ac].get("mod"); return f"{MODS}/{m}" if m and MODS else None


def mod_textures(ac):
    """Textures an aircraft mod brings along: name without ending -> file, or archive::file."""
    out = {}; m = mod(ac)
    for f in glob.glob(f"{m}/Textures/**/*", recursive=True) if m else []:
        f = f.replace("\\", "/"); s, e = os.path.splitext(os.path.basename(f).lower())
        if e in (".dds", ".tga", ".png"): out.setdefault(s, f)
        elif e == ".zip":
            import zipfile
            for n in zipfile.ZipFile(f).namelist():
                s2, e2 = os.path.splitext(os.path.basename(n).lower())
                if e2 in (".dds", ".tga", ".png"): out.setdefault(s2, f"{f}::{n}")
    return out


# WT parts that no ray may hit if nothing of them can be seen from outside, by pair. The Su-33's wheel bay lies where the land-based Flankers have closed skin under
# the wing root: its struts and wheels came out there as black and green patches. (Not for all pairs: the inside of a wheel well may take its colour from them.)
# Second value: single faces as well (the wheel bay walls are dark red and showed through the gap of the door).
DROP = {"spitfire_lf_mk9c_cw_greece__spit9cw": ["^prop0", True], "l_39za__l39c": ["^cannon", False, True], "su_33__j11a": ["^(gear|wheel)_", True], "su_33__su27": ["^(gear|wheel)_", True]}
# a patch of the War Thunder model moved on its own: part, (x: whole way, x: none, lowest and highest z), way. The Mirage's panel under the rudder sits 34 mm lower than DCS's: the spine cut the feet off its number
NUDGE = {f"mirage_f1c__{v}": [["^tail$", [-5.95, -5.75, .6, .84], [0, 0, .034]]] for v in ("f1ce", "f1be")}; NUDGE["mirage_f1c__f1be"][0][2] = [.025, 0, .034]  # its panel ends earlier: the C touched the rim


def edm(ac):
    frame = AIRFRAMES[ac]
    if frame.get("mod"):
        return f"{mod(ac)}/Shapes/{frame['edm']}" if mod(ac) else None
    return _idx().get(frame["edm"].lower())


def stock_dirs(ac):
    out = []
    for n in AIRFRAMES[ac]["stock"]:
        if mod(ac): out.append(f"{mod(ac)}/Liveries/{n}"); continue
        for p in ("Bazar/Liveries", "CoreMods/aircraft/*/Liveries", "CoreMods/WWII Units/*/Liveries", "Mods/aircraft/*/Liveries"):
            out += [d.replace("\\", "/") for d in glob.glob(f"{DCS}/{p}/*") if os.path.basename(d).lower() == n.lower()]
    return list(dict.fromkeys(out))
