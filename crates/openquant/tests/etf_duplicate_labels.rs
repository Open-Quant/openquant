use std::fs;

use openquant::etf_trick::{EtfTrick, EtfTrickError, Table};

fn table(columns: [&str; 2], rows: [[f64; 2]; 4]) -> Table {
    Table {
        index: (0..rows.len()).map(|i| i.to_string()).collect(),
        columns: columns.map(str::to_owned).to_vec(),
        values: rows.map(|row| row.to_vec()).to_vec(),
    }
}

#[test]
fn unique_columns_align_by_instrument_not_position() {
    let etf = EtfTrick::from_tables(
        table(["CL", "NG"], [[8.0, 8.0]; 4]),
        table(["NG", "CL"], [[16.0, 12.0]; 4]),
        table(["CL", "NG"], [[0.5, 0.5]; 4]),
        table(["CL", "NG"], [[0.0, 0.0]; 4]),
        None,
    )
    .unwrap();
    let series = etf.get_etf_series(4).unwrap();
    assert_eq!(series, [("1".to_owned(), 1.0), ("2".to_owned(), 1.75)]);
}

#[test]
fn duplicate_allocation_labels_do_not_silently_duplicate_exposure() {
    let result = EtfTrick::from_tables(
        table(["CL", "NG"], [[8.0, 8.0]; 4]),
        table(["NG", "CL"], [[16.0, 12.0]; 4]),
        table(["CL", "CL"], [[0.5, 0.5]; 4]),
        table(["CL", "NG"], [[0.0, 0.0]; 4]),
        None,
    );
    assert_eq!(result.unwrap_err(), EtfTrickError::ColumnMismatch);
}

#[test]
fn csv_duplicate_allocations_use_the_same_validation() {
    let dir = std::env::temp_dir().join(format!("openquant-duplicate-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let csv = [
        ("open.csv", "date,CL,NG\n0,8,8\n1,8,8\n2,8,8\n3,8,8\n"),
        ("close.csv", "date,NG,CL\n0,16,12\n1,16,12\n2,16,12\n3,16,12\n"),
        ("alloc.csv", "date,CL,CL\n0,0.5,0.5\n1,0.5,0.5\n2,0.5,0.5\n3,0.5,0.5\n"),
        ("costs.csv", "date,CL,NG\n0,0,0\n1,0,0\n2,0,0\n3,0,0\n"),
    ];
    let [open, close, alloc, costs] = csv.map(|(name, content)| {
        let path = dir.join(name);
        fs::write(&path, content).unwrap();
        path.to_string_lossy().into_owned()
    });
    let result = EtfTrick::from_csv(&open, &close, &alloc, &costs, None).unwrap().get_etf_series(4);
    fs::remove_dir_all(dir).unwrap();
    assert_eq!(result.unwrap_err(), EtfTrickError::ColumnMismatch);
}
