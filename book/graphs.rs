// Static SVG renderer for the guide. Only numbers cross the build interface.
mod components {
    #[allow(dead_code)]
    pub mod topcoat_graph;
}

use components::topcoat_graph::{
    fmt::num,
    layout::{BarOptions, Tick, XyOptions, bar_layout, xy_layout},
    path::{Curve, line},
};
use std::io::{self, BufRead};

fn plot(ticks: &[Tick], count: usize, draw: impl FnOnce()) {
    print!(r#"<div class="graph"><div data-chart="value-axis" aria-hidden="true">"#);
    for tick in ticks {
        print!(
            r#"<span data-chart="tick" style="top:{}%">{}</span>"#,
            num(tick.position),
            tick.label
        );
    }
    print!(
        r#"</div><div data-chart="plot" tabindex="0" role="slider" aria-valuemin="1" aria-valuemax="{count}" aria-valuenow="1">"#
    );
    for tick in ticks {
        print!(
            r#"<div data-chart="grid-line" style="top:{}%"></div>"#,
            num(tick.position)
        );
    }
    print!(r#"<svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">"#);
    draw();
    println!(
        r#"</svg><output hidden aria-hidden="true"></output></div><div data-chart="category-axis" aria-hidden="true"></div></div>"#
    );
}

fn draw_line(path: &str) {
    print!(
        r#"<path data-chart="line" d="{}" fill="none" stroke="currentColor" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" vector-effect="non-scaling-stroke"/>"#,
        path
    );
}

fn main() {
    // One request per line. Paired series share a value axis but get separate plots.
    for request in io::stdin().lock().lines() {
        let request = request.unwrap();
        let (kind, values) = request.split_once(' ').unwrap();
        let rows: Vec<Vec<f64>> = values
            .split('|')
            .map(|row| row.split_whitespace().map(|s| s.parse().unwrap()).collect())
            .collect();
        let n = rows[0].len();
        assert!(n > 0 && rows.iter().all(|row| row.len() == n));
        let (times, measurements) = if kind == "timed" {
            (Some(&rows[0]), &rows[1..])
        } else {
            (None, &rows[..])
        };
        let series: Vec<_> = measurements.iter().map(Vec::as_slice).collect();
        if let Some(sizes) = kind.strip_prefix("groups:") {
            // Compute one domain for every member and prototype in this fit.
            let layout = xy_layout(
                n,
                &series,
                &XyOptions {
                    tick_target: 3,
                    ..Default::default()
                },
            );
            let mut shapes = layout.series.iter();
            for size in sizes.split(',') {
                let count = size.parse::<usize>().unwrap();
                plot(&layout.ticks, n, || {
                    for _ in 0..count {
                        draw_line(&shapes.next().unwrap().line);
                    }
                });
            }
            assert!(shapes.next().is_none());
            continue;
        }
        match kind {
            "bar" => {
                let layout = bar_layout(
                    n,
                    &series,
                    &BarOptions {
                        tick_target: 3,
                        ..Default::default()
                    },
                );
                plot(&layout.ticks, n, || {
                    for bar in layout.bars {
                        let r = bar.rect;
                        print!(
                            r#"<rect data-chart="bar" x="{}" y="{}" width="{}" height="{}"/>"#,
                            num(r.x),
                            num(r.y),
                            num(r.width),
                            num(r.height)
                        );
                    }
                });
            }
            "line" | "timed" => {
                let layout = xy_layout(
                    n,
                    &series,
                    &XyOptions {
                        tick_target: 3,
                        ..Default::default()
                    },
                );
                for mut shape in layout.series {
                    if let Some(t) = times {
                        for (point, x) in shape.points.iter_mut().zip(t) {
                            if let Some((px, _)) = point {
                                *px = 100.0 * (x - t[0]) / (t[n - 1] - t[0]);
                            }
                        }
                        shape.line = line(&shape.points, Curve::Linear);
                    }
                    plot(&layout.ticks, n, || {
                        draw_line(&shape.line);
                    });
                }
            }
            _ => panic!("unknown graph type: {kind}"),
        }
    }
}
