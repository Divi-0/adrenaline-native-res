#!/bin/sh
# Makes the generated shader variants in vita/shaders from their
# sources (one source of truth each, a #define selecting the variant):
#   nativeres_raw_plain_v.cg        nativeres_raw_v.cg + RAW_PLAIN (one bone, no lights)
#   nativeres_raw_plain4_v.cg       nativeres_raw_v.cg + RAW_PLAIN4 (up to four bones, no lights)
#   nativeres_raw_lit1_v.cg         nativeres_raw_v.cg + RAW_LIT1 (one bone, lights)
#   nativeres_raw_lit4_v.cg         nativeres_raw_v.cg + RAW_LIT4 (up to four bones, lights)
#   nativeres_raw_lit1flat_v.cg     nativeres_raw_v.cg + RAW_LIT1_FLAT (RAW_LIT1, coefficient <= 0, 3 lights)
#   nativeres_raw_lit4flat_v.cg     nativeres_raw_v.cg + RAW_LIT4_FLAT (RAW_LIT4, coefficient <= 0, 3 lights)
#   nativeres_raw_lit1point_v.cg    nativeres_raw_v.cg + RAW_LIT1_POINT (RAW_LIT1 with point lights; generic colour only)
#   nativeres_raw_lit4point_v.cg    nativeres_raw_v.cg + RAW_LIT4_POINT (RAW_LIT4 with point lights; generic colour only)
#   nativeres_raw_normaltexgen_v.cg nativeres_raw_v.cg + RAW_PLAIN RAW_TEXGEN_NORMAL (texture coordinates from
#                                   the normal; generic colour only, no PSP-depth twin)
#   nativeres_raw_<variant>_<colour>_v.cg  each of these six + RAW_COLOR_<colour> (none, 5650,
#                                   5551, 4444, 8888: the vertex colour format fixed)
#   nativeres_textured_fix_f.cg     nativeres_textured_f.cg + BLEND_FIX (grey FIX B blending)
#   nativeres_raw_sprite_factors_v.cg  nativeres_raw_sprite_v.cg + SPRITE_FACTORS
#   nativeres_textured_nospec_f.cg  nativeres_textured_f.cg + NO_SPECULAR (draws whose specular part is 0)
#   nativeres_textured_test_fix_f.cg nativeres_textured_test_f.cg + BLEND_FIX
#   nativeres_textured_testmask_f.cg nativeres_textured_test_f.cg + ALPHA_MASK (the GE's alpha-test mask)
#   nativeres_textured[_fix|_test|_test_fix|_flat]_slope_f.cg
#                                   the textured, BLEND_FIX, alpha-test and flat programs + SLOPE_LOD
#                                   (the GE's slope level mode, setting `slopemip`)
#   nativeres_textured_double_f.cg  nativeres_textured_flat_f.cg + DOUBLE_ALPHA (source factor 2 x source
#                                   alpha beside a destination factor of the plain alpha)
#   nativeres_textured_test[_fix]_snap_f.cg
#                                   the alpha-test and its BLEND_FIX program + TEXEL_SNAP (draws on the
#                                   texel grid whose triangles the GE samples off the texel's centre)
#   nativeres_textured_ge_f.cg      nativeres_textured_f.cg + GE_FILTER (the GE's bilinear filter,
#                                   draws reading our targets; no PSP-depth twin: that set's
#                                   textured programs all filter as the GE)
#   nativeres_textured_fix_ge_f.cg  nativeres_textured_f.cg + BLEND_FIX GE_FILTER
#   nativeres_color_read_f.cg       nativeres_textured_read_f.cg + UNTEXTURED (16-bit targets, untextured)
#   nativeres_textured_read_<way>_f.cg, nativeres_color_read_<way>_f.cg
#                                   the same + READ_NORMAL / READ_ADD / READ_OFF, the normalkeep and
#                                   addkeep ones also READ_KEEP_ALPHA, the textured ...test ones also
#                                   READ_TEST (fast 5551 variants, programs.rs read_gxp); each
#                                   of these also as ...dither_f with READ_DITHER
#   nativeres_textured_read_<way>565[test][dither]_f.cg, nativeres_color_read_<way>565[dither]_f.cg
#                                   the fast ways for 565 targets (READ_565), with invisible565;
#                                   textured also ..565nofog.. (NO_FOG: draws without fog)
#   nativeres_color_read_subtract565_f.cg
#                                   UNTEXTURED READ_SUBTRACT READ_565 (one, one, reverse subtract)
#   nativeres_color_read_invisible[keep][dither]_f.cg
#                                   UNTEXTURED READ_INVISIBLE (normal blends of alpha 0)
#   nativeres_color_read_normalwhite[keep]dither_f.cg
#                                   UNTEXTURED READ_WHITE READ_DITHER (5551 dithered normal blends of
#                                   a white source with vertex alphas <= 15)
#   nativeres_textured_read_{normal,off}nofog_f.cg
#                                   the 5551 normal and off ways + NO_FOG (draws without fog, undithered, untested)
#   nativeres_textured_read_{normal,add}nofogtest[dither]_f.cg, nativeres_textured_read_offnofogdither_f.cg
#                                   the same with the alpha test, added too, and dithered (Phantasy Star Portable)
#   nativeres_textured_read_addwhitedither_f.cg
#                                   READ_ADD_WHITE READ_DITHER (5551 dithered adds of a white source of one alpha)
#   nativeres_textured_read_{normal[keep],off}[test][dither]snap_f.cg
#                                   the 5551 normal and off ways + TEXEL_SNAP (sprites and triangles on the texel grid)
#   nativeres_textured_read_one565nofog_f.cg
#                                   READ_ONE READ_565 NO_FOG (one, one, add)
#   nativeres_textured_read_max565nofog_f.cg
#                                   READ_MAX READ_565 NO_FOG (the larger of colour and target)
#   nativeres_textured_read_{normal,off}spec565nofog[test]_f.cg
#                                   the 565 normal and off ways + READ_SPECULAR (LIGHTMODE 1's separate specular)
#   nativeres_textured_read_{normal,off}565nofog[test|dither]centre_f.cg
#                                   the fogless 565 normal and off ways + TEXEL_SNAP SNAP_CENTRE (2D a hair off
#                                   one texel per pixel: Need for Speed Underground Rivals)
#   nativeres_textured_read_{normal,add}test[dither]centreshort_f.cg, nativeres_textured_read_offsnapshort_f.cg
#                                   5551 ways + NO_FOG TEXEL_SNAP [SNAP_CENTRE] SNAP_SHORT (Phantasy Star Portable)
#   nativeres_textured_read_<way>widekeep[nofog][test][snap]_f.cg, nativeres_color_read_<way>widekeep_f.cg
#                                   8-bit targets (READ_WIDE READ_KEEP_ALPHA: the normal / add blend as
#                                   the GE does, no cut; frame read)
#   nativeres_color_read_normalflatwidekeep_f.cg
#                                   UNTEXTURED READ_NORMAL READ_FLAT READ_WIDE READ_KEEP_ALPHA (8-bit targets, triangles
#                                   of one color each: the source's term comes as the vertex color)
#   nativeres_textured_read_{normalwidemark,addwidemarknofog}_f.cg
#                                   8-bit targets, READ_STENCIL READ_STENCIL_TEST: the stencil tested and written
#   nativeres_textured_read_{normal,add}widestencil[nofog][test]_f.cg
#                                   8-bit targets, READ_STENCIL: the normal / additive blend that
#                                   writes the draw's stencil value as the alpha
#   nativeres_textured_read_normalwidestest[nofog][test]_f.cg
#                                   8-bit targets, READ_STENCIL_TEST: the normal blend of a draw that
#                                   tests the stencil (the target's alpha) and keeps it
# Run after changing a source, then compile the shaders on the Vita
# (README.md "Shaders").
cd "$(dirname "$0")/../vita/shaders"
variant() {  # <source stem> "<define> ..." <output stem>
  {
    echo "// GENERATED by scripts/shader-variants.sh from $1.cg: do not edit."
    # GE_DEPTH's integer and bit steps are exact only without fast maths and
    # fast precision (the device test's program had neither; with them God of
    # War's Kratos lost his face, 2026-11-24): compile options for its twins.
    case " $2 " in *" GE_DEPTH "*) echo "// shacc: precise"; echo "// shacc: exact-math" ;; esac
    for define in $2; do echo "#define $define 1"; done
    cat "$1.cg"
  } > "$3.cg"
  echo "wrote $3.cg"
}
variant nativeres_raw_v RAW_PLAIN nativeres_raw_plain_v
variant nativeres_raw_v RAW_PLAIN4 nativeres_raw_plain4_v
variant nativeres_raw_v RAW_LIT1 nativeres_raw_lit1_v
variant nativeres_raw_v RAW_LIT4 nativeres_raw_lit4_v
variant nativeres_raw_v RAW_LIT1_FLAT nativeres_raw_lit1flat_v
variant nativeres_raw_v RAW_LIT4_FLAT nativeres_raw_lit4flat_v
variant nativeres_raw_v RAW_LIT1_POINT nativeres_raw_lit1point_v
variant nativeres_raw_v RAW_LIT4_POINT nativeres_raw_lit4point_v
variant nativeres_raw_v "RAW_PLAIN RAW_TEXGEN_NORMAL" nativeres_raw_normaltexgen_v
# Each of them but that one with a fixed vertex colour format (RAW_COLOR_*).
for v in PLAIN:plain PLAIN4:plain4 LIT1:lit1 LIT4:lit4 LIT1_FLAT:lit1flat LIT4_FLAT:lit4flat; do
  for color in NONE 5650 5551 4444 8888; do
    lower=$(echo $color | tr A-Z a-z)
    variant nativeres_raw_v "RAW_${v%%:*} RAW_COLOR_$color" nativeres_raw_${v#*:}_${lower}_v
  done
done
# Sprites added onto 565 targets (core frame.rs `ReadWay::SpriteAdd`).
variant nativeres_raw_sprite_v SPRITE_FACTORS nativeres_raw_sprite_factors_v
variant nativeres_textured_f BLEND_FIX nativeres_textured_fix_f
variant nativeres_textured_f NO_SPECULAR nativeres_textured_nospec_f
variant nativeres_textured_f GE_FILTER nativeres_textured_ge_f
variant nativeres_textured_f "BLEND_FIX GE_FILTER" nativeres_textured_fix_ge_f
variant nativeres_textured_test_f BLEND_FIX nativeres_textured_test_fix_f
variant nativeres_textured_test_f ALPHA_MASK nativeres_textured_testmask_f
variant nativeres_textured_f SLOPE_LOD nativeres_textured_slope_f
variant nativeres_textured_f "BLEND_FIX SLOPE_LOD" nativeres_textured_fix_slope_f
variant nativeres_textured_test_f SLOPE_LOD nativeres_textured_test_slope_f
variant nativeres_textured_test_f "BLEND_FIX SLOPE_LOD" nativeres_textured_test_fix_slope_f
variant nativeres_textured_test_f TEXEL_SNAP nativeres_textured_test_snap_f
variant nativeres_textured_test_f "BLEND_FIX TEXEL_SNAP" nativeres_textured_test_fix_snap_f
variant nativeres_textured_flat_f SLOPE_LOD nativeres_textured_flat_slope_f
variant nativeres_textured_flat_f DOUBLE_ALPHA nativeres_textured_double_f
variant nativeres_textured_read_f UNTEXTURED nativeres_color_read_f
for dither in "" dither; do
  DITHER=$([ -n "$dither" ] && echo READ_DITHER)
  for way in normal add off; do
    WAY=READ_$(echo $way | tr a-z A-Z)
    variant nativeres_textured_read_f "$WAY $DITHER" nativeres_textured_read_${way}${dither}_f
    variant nativeres_textured_read_f "$WAY READ_TEST $DITHER" nativeres_textured_read_${way}test${dither}_f
    variant nativeres_textured_read_f "UNTEXTURED $WAY $DITHER" nativeres_color_read_${way}${dither}_f
    # READ_OFF keeps the alpha by GXM's colour mask: no keep variant.
    if [ $way != off ]; then
      variant nativeres_textured_read_f "$WAY READ_KEEP_ALPHA $DITHER" nativeres_textured_read_${way}keep${dither}_f
      variant nativeres_textured_read_f "$WAY READ_KEEP_ALPHA READ_TEST $DITHER" nativeres_textured_read_${way}keeptest${dither}_f
      variant nativeres_textured_read_f "UNTEXTURED $WAY READ_KEEP_ALPHA $DITHER" nativeres_color_read_${way}keep${dither}_f
    fi
  done
  # 565 targets (READ_565: green cut to 6 bits; no keep-alpha ones).
  for way in normal add off; do
    WAY=READ_$(echo $way | tr a-z A-Z)
    variant nativeres_textured_read_f "$WAY READ_565 $DITHER" nativeres_textured_read_${way}565${dither}_f
    variant nativeres_textured_read_f "$WAY READ_565 READ_TEST $DITHER" nativeres_textured_read_${way}565test${dither}_f
    variant nativeres_textured_read_f "UNTEXTURED $WAY READ_565 $DITHER" nativeres_color_read_${way}565${dither}_f
    # Draws without fog (NO_FOG: the fog part left out, ~14 instructions).
    variant nativeres_textured_read_f "$WAY READ_565 NO_FOG $DITHER" nativeres_textured_read_${way}565nofog${dither}_f
    variant nativeres_textured_read_f "$WAY READ_565 NO_FOG READ_TEST $DITHER" nativeres_textured_read_${way}565nofogtest${dither}_f
  done
  variant nativeres_textured_read_f "UNTEXTURED READ_INVISIBLE READ_565 $DITHER" nativeres_color_read_invisible565${dither}_f
  # One, one, reverse subtract: untextured 565, undithered only (ReadWay::Subtract).
  if [ -z "$dither" ]; then
    variant nativeres_textured_read_f "UNTEXTURED READ_SUBTRACT READ_565" nativeres_color_read_subtract565_f
  fi
  # One, one, add: textured 565, undithered, without fog only (ReadWay::One).
  if [ -z "$dither" ]; then
    variant nativeres_textured_read_f "READ_ONE READ_565 NO_FOG" nativeres_textured_read_one565nofog_f
    # The larger of colour and target, for the same draws (ReadWay::Max).
    variant nativeres_textured_read_f "READ_MAX READ_565 NO_FOG" nativeres_textured_read_max565nofog_f
    # The normal and off ways with the separate specular colour (ReadWay::NormalSpecular, OffSpecular).
    for way in normal off; do
      WAY=READ_$(echo $way | tr a-z A-Z)
      variant nativeres_textured_read_f "$WAY READ_SPECULAR READ_565 NO_FOG" nativeres_textured_read_${way}spec565nofog_f
      variant nativeres_textured_read_f "$WAY READ_SPECULAR READ_565 NO_FOG READ_TEST" nativeres_textured_read_${way}spec565nofogtest_f
    done
  fi
  # Untextured only: normal blending of alpha 0 (ReadWay::Invisible).
  variant nativeres_textured_read_f "UNTEXTURED READ_INVISIBLE $DITHER" nativeres_color_read_invisible${dither}_f
  variant nativeres_textured_read_f "UNTEXTURED READ_INVISIBLE READ_KEEP_ALPHA $DITHER" nativeres_color_read_invisiblekeep${dither}_f
  # Untextured 5551, dithered only: white sources of low alpha (ReadWay::NormalWhite).
  if [ -n "$dither" ]; then
    variant nativeres_textured_read_f "UNTEXTURED READ_WHITE $DITHER" nativeres_color_read_normalwhite${dither}_f
    variant nativeres_textured_read_f "UNTEXTURED READ_WHITE READ_KEEP_ALPHA $DITHER" nativeres_color_read_normalwhitekeep${dither}_f
    # Textured 5551: adds of a white source of one alpha (ReadWay::AddWhite).
    variant nativeres_textured_read_f "READ_ADD_WHITE $DITHER" nativeres_textured_read_addwhite${dither}_f
  else
    # 5551 draws without fog (ReadVariant::Fast `fogless`), undithered and untested only.
    variant nativeres_textured_read_f "READ_NORMAL NO_FOG" nativeres_textured_read_normalnofog_f
    variant nativeres_textured_read_f "READ_OFF NO_FOG" nativeres_textured_read_offnofog_f
    variant nativeres_textured_read_f "READ_OFF NO_FOG READ_DITHER" nativeres_textured_read_offnofogdither_f
    variant nativeres_textured_read_f "READ_NORMAL NO_FOG READ_TEST" nativeres_textured_read_normalnofogtest_f
    variant nativeres_textured_read_f "READ_NORMAL NO_FOG READ_TEST READ_DITHER" nativeres_textured_read_normalnofogtestdither_f
    variant nativeres_textured_read_f "READ_ADD NO_FOG READ_TEST" nativeres_textured_read_addnofogtest_f
    variant nativeres_textured_read_f "READ_ADD NO_FOG READ_TEST READ_DITHER" nativeres_textured_read_addnofogtestdither_f
  fi
done
# PSP-depth twins last (they copy the variants above): each program in
# psp_depth_twins.txt again with PSP_DEPTH (the PSP's whole-unit depth written
# by the fragment programs; only for the games core game_quirks.rs lists) and
# the defines listed after it (GE_FILTER: the GE's texture filter),
# nativeres_x_f -> nativeres_x_pspdepth_f. The GE_FILTER ones also as
# nativeres_x_pspwide_f with GE_WIDE: the GE's filter from the U16x4 copies of
# our targets (vita wide_targets.rs; two LINEAR reads), drawn instead
# of the pspdepth twin when the draw's texture is one, and as
# nativeres_x_pspgather_f with GE_GATHER: the GE's filter from one gather of
# the texture as it is (tex2D_gather4).
# A stem marked NO_DEPTH also as nativeres_x_nodepth_f, _nodepthwide_f and
# _nodepthgather_f: those three without PSP_DEPTH, for draws without depth
# test; marked NO_DEPTH_GATHER only as _nodepthgather_f. A stem marked SNAP also as
# nativeres_x_nodepthsnap_f: without PSP_DEPTH, + TEXEL_SNAP (draws on the
# texel grid without depth test; the GE filter's uTexSize carries the offset).
# A stem marked SKIP also as nativeres_x_pspgatherskip_f: the GE_GATHER one +
# SKIP_CLEAR (fragments whose texels are all transparent end at once).
magnified_twins() {
  # The centre texels (GE_MAGNIFIED) of the normal set: each program named in
  # magnified_twins.txt again, nativeres_x_f -> nativeres_x_magnified_f, for
  # draws that may have pixels magnified past the GE's sample steps (core
  # ge_grid.rs). scripts/pack-programs.py packs them.
  grep -v '^#' magnified_twins.txt | tr -d '\r' | while read -r stem; do
    [ -n "$stem" ] || continue
    variant "$stem" GE_MAGNIFIED "${stem%_f}_magnified_f"
  done
}
getexel_twins() {
  # The GE's bilinear filter (GE_SHORT) of the normal set: each program named in
  # getexel_twins.txt, without and with the centre texels. (GE_FILTER beside it where
  # it means whole texels to the program; the frame-read ones would lose ONE_CUT.)
  grep -v '^#' getexel_twins.txt | tr -d '\r' | while read -r stem; do
    [ -n "$stem" ] || continue
    defines="GE_FILTER GE_SHORT"
    case $stem in nativeres_textured_read_*) defines=GE_SHORT ;; esac
    variant "$stem" "$defines" "${stem%_f}_getexel_f"
    variant "$stem" "$defines GE_MAGNIFIED" "${stem%_f}_getexelmagnified_f"
  done
}
twins() {
  grep -v '^#' psp_depth_twins.txt | tr -d '\r' | while read -r stem defines; do
    [ -n "$stem" ] || continue
    # NO_DEPTH is a mark, not a define: the GE_FILTER twins also without PSP_DEPTH (below).
    nodepth=0
    case " $defines " in
      *" NO_DEPTH "*) nodepth=1; defines=$(echo " $defines " | sed 's/ NO_DEPTH / /; s/^ *//; s/ *$//') ;;
    esac
    # NO_DEPTH_GATHER is a mark too: of those only the GE_GATHER one (below).
    nodepthgather=0
    case " $defines " in
      *" NO_DEPTH_GATHER "*) nodepthgather=1; defines=$(echo " $defines " | sed 's/ NO_DEPTH_GATHER / /; s/^ *//; s/ *$//') ;;
    esac
    # SNAP is a mark too: the GE_FILTER program without PSP_DEPTH + TEXEL_SNAP (below).
    snap=0
    case " $defines " in
      *" SNAP "*) snap=1; defines=$(echo " $defines " | sed 's/ SNAP / /; s/^ *//; s/ *$//') ;;
    esac
    # SKIP is a mark too: the GE_GATHER twin also with SKIP_CLEAR (below).
    skip=0
    case " $defines " in
      *" SKIP "*) skip=1; defines=$(echo " $defines " | sed 's/ SKIP / /; s/^ *//; s/ *$//') ;;
    esac
    # The textured ones with the centre texels (GE_MAGNIFIED) in every program
    # (not in the TEXEL_SNAP one, whose draws have their own sample).
    # Nor in the GE_WIDE ones: they draw copies of our targets only, where the
    # rule never applies (core ge_grid.rs `applies`).
    snapped=$defines
    case $stem in nativeres_textured_*_f|nativeres_textured_f) defines="$defines GE_MAGNIFIED" ;; esac
    variant "$stem" "PSP_DEPTH $defines" "${stem%_?}_pspdepth_${stem##*_}"
    case " $defines " in
      *" GE_FILTER "*)
        variant "$stem" "PSP_DEPTH $snapped GE_WIDE" "${stem%_?}_pspwide_${stem##*_}"
        variant "$stem" "PSP_DEPTH $defines GE_GATHER" "${stem%_?}_pspgather_${stem##*_}" ;;
    esac
    if [ $skip = 1 ]; then
      variant "$stem" "PSP_DEPTH $defines GE_GATHER SKIP_CLEAR" "${stem%_?}_pspgatherskip_${stem##*_}"
    fi
    if [ $nodepth = 1 ]; then
      variant "$stem" "$defines" "${stem%_?}_nodepth_${stem##*_}"
      variant "$stem" "$snapped GE_WIDE" "${stem%_?}_nodepthwide_${stem##*_}"
      variant "$stem" "$defines GE_GATHER" "${stem%_?}_nodepthgather_${stem##*_}"
    fi
    if [ $nodepthgather = 1 ]; then
      # (The BLEND_FIX one is for stencil values without fog and specular.)
      case $stem in
        nativeres_textured_fix_f) variant nativeres_textured_flat_f "$defines GE_GATHER STENCIL_VALUE" nativeres_textured_fix_nodepthgather_f ;;
        *) variant "$stem" "$defines GE_GATHER" "${stem%_?}_nodepthgather_${stem##*_}" ;;
      esac
    fi
    if [ $snap = 1 ]; then
      variant "$stem" "$snapped TEXEL_SNAP" "${stem%_?}_nodepthsnap_${stem##*_}"
    fi
  done
}
# 8-bit targets (God of War): the GE's normal / additive blend without a cut
# (READ_WIDE, frame read; the target's alpha always kept: core frame.rs
# `wide_variant`), with and without fog and alpha test.
for way in normal add; do
  WAY=READ_$(echo $way | tr a-z A-Z)
  variant nativeres_textured_read_f "$WAY READ_WIDE READ_KEEP_ALPHA" nativeres_textured_read_${way}widekeep_f
  variant nativeres_textured_read_f "$WAY READ_WIDE READ_KEEP_ALPHA READ_TEST" nativeres_textured_read_${way}widekeeptest_f
  variant nativeres_textured_read_f "$WAY READ_WIDE READ_KEEP_ALPHA NO_FOG" nativeres_textured_read_${way}widekeepnofog_f
  variant nativeres_textured_read_f "$WAY READ_WIDE READ_KEEP_ALPHA NO_FOG READ_TEST" nativeres_textured_read_${way}widekeepnofogtest_f
  # Their TEXEL_SNAP twins (draws on the texel grid the GE samples off the texel's centre).
  variant nativeres_textured_read_f "$WAY READ_WIDE READ_KEEP_ALPHA TEXEL_SNAP" nativeres_textured_read_${way}widekeepsnap_f
  variant nativeres_textured_read_f "$WAY READ_WIDE READ_KEEP_ALPHA READ_TEST TEXEL_SNAP" nativeres_textured_read_${way}widekeeptestsnap_f
  variant nativeres_textured_read_f "$WAY READ_WIDE READ_KEEP_ALPHA NO_FOG TEXEL_SNAP" nativeres_textured_read_${way}widekeepnofogsnap_f
  variant nativeres_textured_read_f "$WAY READ_WIDE READ_KEEP_ALPHA NO_FOG READ_TEST TEXEL_SNAP" nativeres_textured_read_${way}widekeepnofogtestsnap_f
  variant nativeres_textured_read_f "UNTEXTURED $WAY READ_WIDE READ_KEEP_ALPHA" nativeres_color_read_${way}widekeep_f
done
# 8-bit targets: the normal and additive blends that write the draw's stencil
# value as the alpha (READ_STENCIL in place of READ_KEEP_ALPHA: stencil states
# that write a value without a test, core frame.rs `wide_stencil_variant`;
# Kenka Bancho's world), without and with the alpha test. PSP-depth twins of the untested
# ones without fog only (God of War).
for way in normal add; do
  WAY=READ_$(echo $way | tr a-z A-Z)
  variant nativeres_textured_read_f "$WAY READ_WIDE READ_STENCIL" nativeres_textured_read_${way}widestencil_f
  variant nativeres_textured_read_f "$WAY READ_WIDE READ_STENCIL READ_TEST" nativeres_textured_read_${way}widestenciltest_f
  # Without the fog step, for draws whose fog is proven to change nothing
  # (core fog_proof.rs; Kenka Bancho fogs every 3D draw, nearly all at factor 255).
  variant nativeres_textured_read_f "$WAY READ_WIDE READ_STENCIL NO_FOG" nativeres_textured_read_${way}widestencilnofog_f
  variant nativeres_textured_read_f "$WAY READ_WIDE READ_STENCIL NO_FOG READ_TEST" nativeres_textured_read_${way}widestencilnofogtest_f
done
# 8-bit targets: the normal blend of a draw whose stencil state tests the
# target's alpha and writes nothing (READ_STENCIL_TEST with READ_KEEP_ALPHA:
# core frame.rs `ReadVariant::Fast::stencil_test`; Kenka Bancho's HUD flames),
# with and without fog and alpha test. No PSP-depth twins.
variant nativeres_textured_read_f "READ_NORMAL READ_WIDE READ_KEEP_ALPHA READ_STENCIL_TEST" nativeres_textured_read_normalwidestest_f
variant nativeres_textured_read_f "READ_NORMAL READ_WIDE READ_KEEP_ALPHA READ_STENCIL_TEST READ_TEST" nativeres_textured_read_normalwidestesttest_f
variant nativeres_textured_read_f "READ_NORMAL READ_WIDE READ_KEEP_ALPHA READ_STENCIL_TEST NO_FOG" nativeres_textured_read_normalwidestestnofog_f
variant nativeres_textured_read_f "READ_NORMAL READ_WIDE READ_KEEP_ALPHA READ_STENCIL_TEST NO_FOG READ_TEST" nativeres_textured_read_normalwidestestnofogtest_f
# 8-bit targets: the draws whose stencil state tests and writes a value (READ_STENCIL_TEST
# with READ_STENCIL, core frame.rs `wide_stencil_mark_variant`): the two ways God of War's
# sprites take. Used in the PSP-depth set only (their twins).
variant nativeres_textured_read_f "READ_NORMAL READ_WIDE READ_STENCIL READ_STENCIL_TEST" nativeres_textured_read_normalwidemark_f
variant nativeres_textured_read_f "READ_ADD READ_WIDE READ_STENCIL READ_STENCIL_TEST NO_FOG" nativeres_textured_read_addwidemarknofog_f
# FIX B onto 8-bit targets with the stencil test (READ_FIXB, core frame.rs
# `ReadWay::FixB`): God of War's full-screen stencil pass and bloom downsampling.
variant nativeres_textured_read_f "READ_FIXB READ_WIDE READ_KEEP_ALPHA" nativeres_textured_read_fixbwidekeep_f
# Untextured triangles of one color each (core frame.rs `ReadWay::NormalFlat`).
variant nativeres_textured_read_f "UNTEXTURED READ_NORMAL READ_FLAT READ_WIDE READ_KEEP_ALPHA" nativeres_color_read_normalflatwidekeep_f
variant nativeres_textured_read_f "READ_FIXB READ_WIDE READ_KEEP_ALPHA TEXEL_SNAP" nativeres_textured_read_fixbwidekeepsnap_f
# The generic textured frame-read program's TEXEL_SNAP twin (stencil values, masked tests).
variant nativeres_textured_read_f TEXEL_SNAP nativeres_textured_read_snap_f
# TEXEL_SNAP twins of the 5551 normal and off ways (Monster Hunter Freedom's menu
# backgrounds: full-screen sprites on the texel grid, dithered, alpha-tested).
for dither in "" dither; do
  DITHER=$([ -n "$dither" ] && echo READ_DITHER)
  for keep in "" keep; do
    KEEP=$([ -n "$keep" ] && echo READ_KEEP_ALPHA)
    for test in "" test; do
      TEST=$([ -n "$test" ] && echo READ_TEST)
      variant nativeres_textured_read_f "READ_NORMAL $KEEP $TEST $DITHER TEXEL_SNAP" nativeres_textured_read_normal${keep}${test}${dither}snap_f
    done
  done
  # The off way (opaque textures: blend and test dropped; also the precut way).
  variant nativeres_textured_read_f "READ_OFF $DITHER TEXEL_SNAP" nativeres_textured_read_off${dither}snap_f
  variant nativeres_textured_read_f "READ_OFF READ_TEST $DITHER TEXEL_SNAP" nativeres_textured_read_offtest${dither}snap_f
done
# Draws sampled at the PSP pixel's centre into 565 targets (Need for Speed Underground
# Rivals: all its 2D, the movies): the fogless normal and off ways it takes.
for way in normal off; do
  WAY=READ_$(echo $way | tr a-z A-Z)
  variant nativeres_textured_read_f "$WAY READ_565 NO_FOG TEXEL_SNAP SNAP_CENTRE" nativeres_textured_read_${way}565nofogcentre_f
  variant nativeres_textured_read_f "$WAY READ_565 NO_FOG READ_DITHER TEXEL_SNAP SNAP_CENTRE" nativeres_textured_read_${way}565nofogdithercentre_f
  variant nativeres_textured_read_f "$WAY READ_565 NO_FOG READ_TEST TEXEL_SNAP SNAP_CENTRE" nativeres_textured_read_${way}565nofogtestcentre_f
done
# Upright layers into 5551 targets (Phantasy Star Portable's 2D), fogless: the ways it
# takes, sampled at the PSP pixel's centre, and an opaque picture off the texel's centre.
for way in normal add; do
  WAY=READ_$(echo $way | tr a-z A-Z)
  variant nativeres_textured_read_f "$WAY NO_FOG READ_TEST TEXEL_SNAP SNAP_CENTRE SNAP_SHORT" nativeres_textured_read_${way}testcentreshort_f
  variant nativeres_textured_read_f "$WAY NO_FOG READ_TEST READ_DITHER TEXEL_SNAP SNAP_CENTRE SNAP_SHORT" nativeres_textured_read_${way}testdithercentreshort_f
done
variant nativeres_textured_read_f "READ_OFF NO_FOG TEXEL_SNAP SNAP_SHORT" nativeres_textured_read_offsnapshort_f
twins
magnified_twins
getexel_twins
