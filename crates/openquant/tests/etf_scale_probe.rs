use openquant::etf_trick::{EtfTrick, Table};

fn table(row: [f64; 2]) -> Table {
    Table {
        index: (0..4).map(|i| i.to_string()).collect(),
        columns: vec!["CL".to_owned(), "NG".to_owned()],
        values: vec![row.to_vec(); 4],
    }
}

fn last_value(weight: f64, open: f64) -> f64 {
    let etf = EtfTrick::from_tables(
        table([open, open]),
        table([open + 4.0, open + 8.0]),
        table([weight, weight]),
        table([0.0, 0.0]),
        None,
    )
    .unwrap();
    etf.get_etf_series(4).unwrap().last().unwrap().1
}

#[test]
fn overflowing_gross_weights_do_not_erase_investment() {
    assert_eq!(last_value(1.0, 8.0), 1.75);
    assert_eq!(last_value(f64::MAX, 8.0), 1.75);
}

#[test]
fn overflowing_gross_times_open_does_not_erase_investment() {
    assert_eq!(last_value(1.0, 16.0), 1.375);
    assert_eq!(last_value(f64::MAX / 16.0, 16.0), 1.375);
}

#[test]
fn subnormal_gross_and_price_do_not_underflow_denominator() {
    let w = f64::from_bits(1);
    let o = f64::MIN_POSITIVE;
    let etf = EtfTrick::from_tables(
        table([o, o]),
        table([2.0 * o, 2.0 * o]),
        table([w, w]),
        table([0.0, 0.0]),
        None,
    )
    .unwrap();
    assert_eq!(etf.get_etf_series(4).unwrap().last().unwrap().1, 2.0);
}

#[test]
fn signed_extreme_weights_preserve_net_exposure() {
    let etf = EtfTrick::from_tables(
        table([8.0, 8.0]),
        table([12.0, 16.0]),
        table([f64::MAX, -f64::MAX]),
        table([0.0, 0.0]),
        None,
    )
    .unwrap();
    assert_eq!(etf.get_etf_series(4).unwrap().last().unwrap().1, 0.75);
}

#[test]
fn large_fx_product_does_not_erase_representable_holdings() {
    let etf = EtfTrick::from_tables(
        table([2.0, 2.0]),
        table([3.0, 3.0]),
        table([1.0, 1.0]),
        table([0.0, 0.0]),
        Some(table([f64::MAX, f64::MAX])),
    )
    .unwrap();
    assert_eq!(etf.get_etf_series(4).unwrap().last().unwrap().1, 1.5);
}
