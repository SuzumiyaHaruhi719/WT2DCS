//! Two-pass 5x5 chamfer transform. Labels are source indices, ties keep the first.
pub fn nearest(width: usize, dist: Vec<f32>) -> (Vec<f32>, Vec<u32>) {
    // OpenCV quantizes the labelled transform to 16.16. A one-ulp tie
    // can select a different source height, changing the outline.
    transform(width, dist, 91750. / 65536., 143976. / 65536.)
}
pub fn distance(width: usize, dist: Vec<f32>) -> Vec<f32> {
    transform(width, dist, 1.4, 2.1969).0
}
fn transform(width: usize, mut dist: Vec<f32>, diagonal: f32, knight: f32) -> (Vec<f32>, Vec<u32>) {
    let mut label: Vec<_> = (0..dist.len() as u32).collect();
    let h = dist.len() / width;
    let w = width as isize;
    let mask = [
        (-1, -2, knight),
        (1, -2, knight),
        (-2, -1, knight),
        (-1, -1, diagonal),
        (0, -1, 1.),
        (1, -1, diagonal),
        (2, -1, knight),
        (-1, 0, 1.),
    ];
    for sign in [1isize, -1] {
        let steps = mask.map(|(dx, dy, cost)| (((dx + dy * w) * sign) as usize, cost));
        for row in 0..h {
            let y = if sign == 1 { row } else { h - 1 - row };
            for col in 0..width {
                let x = if sign == 1 { col } else { width - 1 - col };
                let i = y * width + x;
                if dist[i] == 0. {
                    continue;
                }
                let mut best = dist[i];
                let mut from = i;
                if row >= 2 && x >= 2 && x + 2 < width {
                    for (offset, cost) in steps {
                        let k = i.wrapping_add(offset);
                        let d = dist[k] + cost;
                        if d < best {
                            best = d;
                            from = k
                        }
                    }
                } else {
                    for (dx, dy, cost) in mask {
                        let u = (x as isize + dx * sign) as usize;
                        let v = (y as isize + dy * sign) as usize;
                        if u < width && v < h {
                            let k = v * width + u;
                            let d = dist[k] + cost;
                            if d < best {
                                best = d;
                                from = k
                            }
                        }
                    }
                }
                dist[i] = best;
                label[i] = label[from];
            }
        }
    }
    (dist, label)
}
#[test]
fn labels_do_not_wrap() {
    let mut d = vec![f32::INFINITY; 12];
    d[3] = 0.;
    let (d, l) = nearest(4, d);
    assert!(d[4] > 3.);
    assert_eq!(l[4], 3)
}

#[test]
fn labelled_costs() {
    let mut a = vec![f32::INFINITY; 9];
    a[0] = 0.;
    let (d, labels) = nearest(3, a);
    assert_eq!(d[4] * 65536., 91750.);
    assert_eq!(d[5] * 65536., 143976.);
    assert_eq!(labels[8], 0);
}
