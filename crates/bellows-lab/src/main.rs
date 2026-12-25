use bellows_lab::{Config, MAX_BYTES, Planner, Policy, Topology, parse, report};
use std::{
    env,
    error::Error,
    fs::File,
    io::{self, Read, Write},
    process::ExitCode,
};

const USAGE: &str = "bellows-lab replay|lookahead FILE [--flag value ...]\n       bellows-lab inspect FILE --case NAME --layout NAME [--flag value ...]";

fn run() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os()
        .skip(1)
        .map(|s| s.into_string().map_err(|_| "arguments must be UTF-8"))
        .collect::<Result<Vec<_>, _>>()?
        .into_iter();
    let command = args.next().ok_or(USAGE)?;
    let policies: &[Policy] = match command.as_str() {
        "replay" => &[Policy::Greedy, Policy::Milp],
        "lookahead" => &[Policy::Lookahead],
        "inspect" => &[],
        _ => return Err(USAGE.into()),
    };
    let file = args.next().ok_or(USAGE)?;
    let mut c = Config::default();
    let mut dies = Topology::reference()?.dies().clone();
    let (mut name, mut layout) = (None, None);
    while let Some(flag) = args.next() {
        let v = args
            .next()
            .ok_or_else(|| format!("missing value for {flag}"))?;
        let bad = |_: std::num::ParseFloatError| format!("expected number for {flag}");
        let integer = || {
            v.parse::<usize>()
                .map_err(|_| format!("expected unsigned integer for {flag}"))
        };
        match flag.as_str() {
            "--budgets" => {
                let budgets = v
                    .split(',')
                    .map(|s| s.parse().map_err(bad))
                    .collect::<Result<Vec<_>, _>>()?;
                if budgets.len() != 4 {
                    return Err("--budgets requires four comma-separated GiB values".into());
                }
                for (die, budget) in dies.iter_mut().zip(budgets) {
                    die.budget_gib = budget;
                }
            }
            "--reserve" => c.reserve = v.parse().map_err(bad)?,
            "--kv-kib" => c.kv_kib = v.parse().map_err(bad)?,
            "--slots" => c.slots = integer()?,
            "--sequence-limit" => c.sequence_limit = Some(integer()?),
            "--chunk" => c.chunk = integer()?,
            "--beta" => c.beta = v.parse().map_err(bad)?,
            "--hol" => c.hol = v.parse().map_err(bad)?,
            "--bypass" => c.bypass = v.parse().map_err(|_| "--bypass requires true or false")?,
            "--discount" => c.discount = v.parse().map_err(bad)?,
            "--dp-scale" => c.dp_scale = v.parse().map_err(bad)?,
            "--pair-scale" => c.pair_scale = v.parse().map_err(bad)?,
            "--max-kl" => c.max_kl = v.parse().map_err(bad)?,
            "--case" if command == "inspect" => name = Some(v),
            "--layout" if command == "inspect" => layout = Some(v),
            _ => return Err(format!("unknown option {flag} for {command}").into()),
        }
    }
    let topology = Topology::new(dies)?;
    let mut data = String::new();
    File::open(&file)
        .map_err(|e| format!("{file}: {e}"))?
        .take(MAX_BYTES as u64 + 1)
        .read_to_string(&mut data)?;
    let cases = parse(&data)?;
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    if command == "inspect" {
        let name = name.ok_or(USAGE)?;
        let layout = layout.ok_or(USAGE)?;
        let case = cases
            .iter()
            .find(|x| x.name == name)
            .ok_or_else(|| format!("unknown case {name}"))?;
        let planner = Planner::new(&case.jobs, &topology, &c)?;
        let l = planner
            .layouts()
            .iter()
            .find(|l| l.name == layout)
            .ok_or_else(|| format!("unknown layout {layout}"))?;
        serde_json::to_writer_pretty(&mut stdout, &planner.inspect(&name, l)?)?;
        writeln!(stdout)?;
    } else {
        for case in &cases {
            case.validate(&c)
                .map_err(|e| format!("{}: {e}", case.name))?;
        }
        writeln!(stdout, "{}", report::HEADER)?;
        for case in &cases {
            let planner = Planner::new(&case.jobs, &topology, &c)?;
            for l in planner.layouts() {
                for &policy in policies {
                    let out = planner
                        .solve(l, policy)
                        .map_err(|e| format!("{}/{}/{policy:?}: {e}", case.name, l.name))?;
                    writeln!(stdout, "{}", report::csv(&case.name, &out))?;
                }
            }
        }
    }
    stdout.flush()?;
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("bellows-lab: {e}");
            ExitCode::FAILURE
        }
    }
}
