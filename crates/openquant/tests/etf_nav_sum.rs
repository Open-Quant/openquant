use openquant::etf_trick::{EtfTrick, Table};

fn series<const N: usize>(alloc: Vec<[f64; N]>, carry: Vec<[f64; N]>) -> Vec<f64> {
    let rows = alloc.len();
    let table = |values: Vec<[f64; N]>| Table {
        index: (0..rows).map(|i| i.to_string()).collect(),
        columns: (0..N).map(|i| i.to_string()).collect(),
        values: values.into_iter().map(|row| row.to_vec()).collect(),
    };
    // With N=2, unit holdings result from equal weights and 0.5 opens when NAV is 1.
    let price = table(vec![[0.5; N]; rows]);
    EtfTrick::from_tables(price.clone(), price, table(alloc), table(carry), None)
        .unwrap()
        .get_etf_series(100)
        .unwrap()
        .into_iter()
        .map(|(_, value)| value)
        .collect()
}

#[test]
fn cancelling_pnl_preserves_nav_used_to_rebalance() {
    let huge = 2.0f64.powi(1023);
    for terms in [[huge, -huge], [-huge, huge]] {
        let result = series(
            vec![[1., 1.], [1., 1.], [1., 0.], [1., 0.], [1., 0.]],
            vec![[0.; 2], [0.; 2], terms, [0.25, 0.], [0.; 2]],
        );
        assert_eq!(result, vec![1., 1., 1.5]);
    }
}

#[test]
fn round_opening_nav_and_pnl_together_not_as_separate_subtotal() {
    let huge = 2.0f64.powi(54);
    let result =
        series(vec![[1., 1.]; 5], vec![[0.; 2], [0.; 2], [huge, -1.], [1., -huge], [0.; 2]]);
    assert_eq!(result, vec![1., huge, 1.]);
}

#[test]
fn mixed_sign_overflow_is_not_terminal_when_the_final_nav_is_finite() {
    let huge = f64::MAX;
    // Four equal allocations at price 0.5 give holdings of 0.5. Separate FX
    // rates of 0.5 at sizing and 1 on this bar give unit converted holdings.
    let rows = |bar| Table {
        index: (0..4).map(|i| i.to_string()).collect(),
        columns: (0..4).map(|i| i.to_string()).collect(),
        values: vec![vec![1.; 4], vec![0.5; 4], bar, vec![0.5; 4]],
    };
    let price = rows(vec![0.5; 4]);
    let result = EtfTrick::from_tables(
        price.clone(),
        price,
        rows(vec![0.5; 4]),
        rows(vec![huge, huge, -huge, -huge]),
        Some(rows(vec![1.; 4])),
    )
    .unwrap()
    .get_etf_series(4)
    .unwrap();
    assert_eq!(result[1].1, 1.);
}

#[test]
fn exact_replay_preserves_nav_before_and_after_a_wide_zero_prefix() {
    const WIDTH: usize = 128;
    let table = |values: Vec<[f64; WIDTH]>| Table {
        index: (0..values.len()).map(|i| i.to_string()).collect(),
        columns: (0..WIDTH).map(|i| i.to_string()).collect(),
        values: values.into_iter().map(|row| row.to_vec()).collect(),
    };
    let price = table(vec![[1.0 / WIDTH as f64; WIDTH]; 4]);
    let allocations = table(vec![[1.0; WIDTH]; 4]);
    let small = 2.0_f64.powi(-54);
    let tiny = 2.0_f64.powi(-108);
    // Both pairs cancel exactly with unit holdings. Move each trigger near either
    // end to cover both short and long prefixes before the reducer restarts.
    for terms in [[f64::MAX, f64::MAX, -f64::MAX, -f64::MAX], [small, tiny, -small, -tiny]] {
        for offset in [0, WIDTH - terms.len()] {
            let mut carry = vec![[0.0; WIDTH]; 4];
            carry[2][offset..offset + terms.len()].copy_from_slice(&terms);
            let etf = EtfTrick::from_tables(
                price.clone(),
                price.clone(),
                allocations.clone(),
                table(carry),
                None,
            )
            .unwrap();
            assert_eq!(
                etf.get_etf_series(100).unwrap(),
                vec![("1".into(), 1.0), ("2".into(), 1.0)]
            );
        }
    }
}
