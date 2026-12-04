use openquant::etf_trick::{EtfTrick, Table};

fn prices(values: [f64; 6]) -> Table {
    Table {
        index: (0..values.len()).map(|i| i.to_string()).collect(),
        columns: vec!["CL".to_owned()],
        values: values.into_iter().map(|v| vec![v]).collect(),
    }
}

#[test]
fn dormant_position_does_not_evaluate_overflowing_carry() {
    let etf = EtfTrick::from_tables(
        prices([8.0; 6]),
        prices([8.0, 8.0, f64::MAX, 16.0, 16.0, 16.0]),
        prices([1.0, 0.0, 1.0, 0.0, 0.0, 0.0]),
        prices([0.0, 0.0, f64::MAX, 0.0, 0.0, 0.0]),
        None,
    )
    .unwrap();

    let series = etf.get_etf_series(6).unwrap();
    assert_eq!(series.iter().map(|(_, value)| *value).collect::<Vec<_>>(), [1.0, 1.0, 2.0, 2.0]);
}
