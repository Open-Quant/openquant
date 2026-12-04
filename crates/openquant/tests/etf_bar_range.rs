use openquant::etf_trick::{EtfTrick, Table};

fn table(value: f64, bar_value: f64) -> Table {
    Table {
        index: (0..4).map(|i| i.to_string()).collect(),
        columns: vec!["CL".to_owned()],
        values: vec![vec![value], vec![value], vec![bar_value], vec![value]],
    }
}

fn nav(open: f64, close: f64, carry: f64, fx: f64) -> f64 {
    EtfTrick::from_tables(
        table(open, open),
        table(open, close),
        table(1.0, 1.0),
        table(0.0, carry),
        Some(table(1.0, fx)),
    )
    .unwrap()
    .get_etf_series(4)
    .unwrap()[1]
        .1
}

#[test]
fn finite_bar_profit_survives_first_product_overflow() {
    assert_eq!(nav(0.5, 0.5, 2.0f64.powi(-1022) / 2.0, 2.0f64.powi(1023)), 3.0);
}

#[test]
fn finite_bar_profit_survives_first_product_underflow() {
    let open = 2.0f64.powi(1022);
    assert_eq!(nav(open, open, 2.0f64.powi(1023), 2.0f64.powi(-53)), 1.0 + f64::EPSILON);
}

#[test]
fn finite_bar_loss_survives_price_difference_overflow() {
    let open = 2.0f64.powi(1023);
    assert_eq!(nav(open, -open, 0.0, 1.0), -1.0);
}

#[test]
fn finite_bar_profit_survives_price_plus_carry_overflow() {
    let open = 2.0f64.powi(1022);
    assert_eq!(nav(open, 2.0 * open, 3.0 * open, 1.0), 5.0);
}

#[test]
fn a_zero_move_is_not_poisoned_by_first_product_overflow() {
    assert_eq!(nav(0.5, 0.5, 0.0, 2.0f64.powi(1023)), 1.0);
}

#[test]
fn carry_can_cancel_extreme_price_move_without_erasing_small_open() {
    assert_eq!(nav(2.0f64.powi(970), -f64::MAX, f64::MAX, 1.0), 0.0);
}
