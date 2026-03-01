use std::io::Write;
use std::process::{Command, Stdio};

fn bin() -> String {
    option_env!("CARGO_BIN_EXE_alphazero")
        .expect("missing test binary path from cargo")
        .to_string()
}

fn valid_input(player: i8) -> String {
    format!("{} {}\n", "0 ".repeat(42).trim_end(), player)
}

#[test]
fn cli_exits_zero_on_valid_board() {
    let mut child = Command::new(bin())
        .args(["--sims", "1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(valid_input(1).as_bytes()).unwrap();
    assert!(child.wait().unwrap().success());
}

#[test]
fn cli_output_is_valid_column() {
    let mut child = Command::new(bin())
        .args(["--sims", "1"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(valid_input(1).as_bytes()).unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let col: usize = String::from_utf8(out.stdout).unwrap().trim().parse().unwrap();
    assert!(col < 7);
}

#[test]
fn cli_exits_nonzero_on_invalid_input() {
    let mut child = Command::new(bin())
        .args(["--sims", "1"])
        .stdin(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"not valid input\n").unwrap();
    assert!(!child.wait().unwrap().success());
}
