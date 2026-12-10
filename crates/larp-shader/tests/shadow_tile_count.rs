//! The replacements of the two programs that sort the screen's tiles into the sun
//! shadow lists: `eae3498e6553afa8` counts the tiles of each class, `b8f3f7979d6bbc50`
//! writes them into the room that was counted. A tile classified differently by the two
//! lands outside its list.
//!
//! The count pass uses the full class mask (`uint mask`, classes 0..=21 of 25); the
//! writer uses compact indices `k0` (0..13) / `k1` (14..17) with sentinel 255. The
//! classification itself -- the `b10`/`b11`/`b13`/`a` conditions and the `c0` and
//! optional `c1` formulas -- is the same in both, which is what is pinned here.

const COUNT: &str = include_str!("../../../shaders/replace/eae3498e6553afa8.compute.hlsl");
const WRITE: &str = include_str!("../../../shaders/replace/b8f3f7979d6bbc50.compute.hlsl");

/// The classification block: from `start` to the closing brace of the enclosing `if`,
/// without comments and indentation.
fn block(source: &str, start: &str) -> Vec<String> {
    let lines: Vec<String> = source
        .lines()
        .map(|l| l.split("//").next().unwrap_or("").trim().to_string())
        .filter(|l| !l.is_empty())
        .collect();
    let s = lines
        .iter()
        .position(|l| l.starts_with(start))
        .unwrap_or_else(|| panic!("block start {start:?} not found"));
    let mut depth = 0i32;
    let mut end = None;
    for (i, l) in lines.iter().enumerate().skip(s + 1) {
        depth += l.matches('{').count() as i32 - l.matches('}').count() as i32;
        if depth == 0 && (l.as_str() == "}" || l.as_str() == "} else {") {
            end = Some(i);
            break;
        }
    }
    let end = end.unwrap_or_else(|| panic!("block from {start:?} does not close"));
    lines[s..=end].to_vec()
}

#[test]
fn the_count_and_the_writer_classify_alike() {
    let count = block(COUNT, "uint mask");
    let write = block(WRITE, "uint k0");
    // The shared conditions: identical lines in both blocks.
    for needle in [
        "bool b10 = ((word >> 10u) & 1u) != 0u;",
        "bool b11 = ((word >> 11u) & 1u) != 0u;",
        "bool b13 = ((word >> 13u) & 1u) != 0u;",
    ] {
        assert!(count.iter().any(|l| l == needle), "count pass lacks {needle}");
        assert!(write.iter().any(|l| l == needle), "writer lacks {needle}");
    }
    // The `a` condition, up to spacing.
    let a_count = "bool a = (word & 0x200u) == 0u && ((word & 16u) | ((k.x >> 8u) & 1u)) != 0u;";
    let a_write = "bool a   = ((word & 0x200u) == 0u) && (((word & 16u) | ((k.x >> 8u) & 1u)) != 0u);";
    assert!(
        count.iter().any(|l| l.split_whitespace().eq(a_count.split_whitespace())),
        "count pass `a` condition drifted"
    );
    assert!(
        write.iter().any(|l| l.split_whitespace().eq(a_write.split_whitespace())),
        "writer `a` condition drifted"
    );
    // The class selector: same mapping, different statement shapes (nested ifs in
    // the count pass, ternaries in the writer). Compare all four (word&2, b11)
    // case formulas across the whole classification block.
    let c0c: String = count.iter().map(|l| l.replace(' ', "")).collect();
    let c0w: String = write.iter().map(|l| l.replace(' ', "")).collect();
    for case in [
        "b10?15u:(a?12u:10u)",
        "b10?6u:(a?3u:1u)",
        "a?(b10?14u:11u):(b10?13u:9u)",
        "a?(b10?5u:2u):(b10?4u:0u)",
    ] {
        assert!(c0c.contains(case), "count c0 selector lost {case}: {c0c}");
        assert!(c0w.contains(case), "writer c0 selector lost {case}: {c0w}");
    }
    // The optional second class: writer k1 = 14 + bit + (b13 ? 2 : 0); count pass
    // c1 = (bit | 18) + (b13 ? 2 : 0). Both sit behind the same 0x2004 gate.
    assert!(count.iter().any(|l| l.contains("(word & 0x2004u) != 0u")));
    assert!(write.iter().any(|l| l.contains("(word & 0x2004u) != 0u")));
    assert!(count
        .iter()
        .any(|l| l.contains("(((word >> 6u) & 1u) | 18u) + (b13 ? 2u : 0u)")));
    assert!(write
        .iter()
        .any(|l| l.contains("14u + ((word >> 6u) & 1u) + (b13 ? 2u : 0u)")));
    // The compact renumbering the writer applies to c0.
    assert!(write.iter().any(|l| l.contains("k0 = (c0 >= 9u) ? (c0 - 2u) : c0;")));
}

#[test]
fn the_count_depends_on_no_wave_size() {
    let code: String = COUNT
        .lines()
        .map(|l| l.split("//").next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !code.contains("Wave") && !code.contains("wave"),
        "a wave operation or WaveSize in the count"
    );
}
