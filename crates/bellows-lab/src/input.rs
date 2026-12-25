use crate::{Error, Profile};
use serde::Serialize;

pub const MAX_BYTES: usize = 1024 * 1024;

#[derive(Debug, Clone, Serialize)]
pub struct Config {
    pub reserve: f64,
    pub slots: usize,
    pub sequence_limit: Option<usize>,
    pub kv_kib: f64,
    pub chunk: usize,
    pub bypass: bool,
    pub beta: f64,
    pub hol: f64,
    pub discount: f64,
    pub dp_scale: f64,
    pub pair_scale: f64,
    pub max_kl: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            reserve: 2.,
            slots: 16,
            sequence_limit: None,
            kv_kib: 64.,
            chunk: 512,
            bypass: false,
            beta: 0.35,
            hol: 4.,
            discount: 0.06,
            dp_scale: 1.,
            pair_scale: 1.,
            max_kl: 0.,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), Error> {
        if !(1..=16).contains(&self.slots) || self.chunk == 0 || self.sequence_limit == Some(0) {
            return Err(Error::Invalid(
                "slots must be 1-16, chunk and sequence limit positive".into(),
            ));
        }
        if !(0.0..1.).contains(&self.discount) || self.max_kl < 0. || !self.max_kl.is_finite() {
            return Err(Error::Invalid(
                "discount must be in [0,1), max-kl finite and nonnegative".into(),
            ));
        }
        // Reject extreme coefficients before feeding a floating point solver.
        for (name, value, lo, hi) in [
            ("reserve", self.reserve, 0., 32.),
            ("beta", self.beta, 0., 1.),
            ("hol", self.hol, 0., 10000.),
            ("kv-kib", self.kv_kib, 1e-6, 1e6),
            ("dp-scale", self.dp_scale, 0.001, 1000.),
            ("pair-scale", self.pair_scale, 0.001, 1000.),
        ] {
            if !(lo..=hi).contains(&value) {
                return Err(Error::Invalid(format!("{name} must be in [{lo},{hi}]")));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Serialize)]
pub struct Job {
    pub profile: Profile,
    pub arrival: f64,
    pub prompt: usize,
    pub output: usize,
    pub cap: usize,
    pub interactive: bool,
}

impl Job {
    pub(crate) fn reservation(&self) -> Option<usize> {
        self.prompt
            .checked_add(self.cap)?
            .checked_next_multiple_of(256)
    }

    fn validate(&self) -> Result<(), &'static str> {
        if !(0.0..=1e7).contains(&self.arrival) {
            return Err("arrival must be finite and in [0,10000000] seconds");
        }
        if self.reservation().is_none() {
            return Err("prompt + cap or page rounding overflow");
        }
        if self.prompt == 0 || self.output == 0 || self.output > self.cap {
            return Err("require positive prompt and 0 < output <= cap");
        }
        if self.prompt.max(self.cap) > 2 * 1024 * 1024 {
            return Err("prompt or cap exceeds 2097152 tokens");
        }
        Ok(())
    }
}

pub(crate) fn validate_case(jobs: &[Job], config: &Config) -> Result<(), Error> {
    config.validate()?;
    if !(1..=8).contains(&jobs.len()) {
        return Err(Error::Limit("expected 1-8 jobs per case".into()));
    }
    let mut work = 0u64;
    for (i, job) in jobs.iter().enumerate() {
        job.validate()
            .map_err(|e| Error::Invalid(format!("job {}: {e}", i + 1)))?;
        // Each job occurs in half the subsets per mask. Count both quantum
        // boundaries and integration windows (including partial windows).
        work += (job.prompt.div_ceil(config.chunk) + job.prompt.div_ceil(512) + job.output) as u64;
    }
    if work << (jobs.len() - 1) > 2_000_000 {
        return Err(Error::Limit(
            "over 2000000 replay steps per mask, reduce outputs or jobs or increase chunk".into(),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize)]
pub struct Case {
    pub name: String,
    pub jobs: Vec<Job>,
}

impl Case {
    pub fn validate(&self, config: &Config) -> Result<(), Error> {
        validate_case(&self.jobs, config)
    }
}

fn row(line: &str) -> Result<(&str, Job), &'static str> {
    let fields = line.split(',').collect::<Vec<_>>();
    let [name, model, arrival, prompt, output, cap, priority] = fields[..] else {
        return Err("expected seven comma-separated fields");
    };
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err("expected case name with ASCII letters, digits, _ or -");
    }
    let job = Job {
        profile: match model {
            "Q" => Profile::Q,
            "N" => Profile::N,
            "N3" => Profile::N3,
            _ => return Err("unsupported profile, expected Q, N or N3"),
        },
        arrival: arrival.parse().map_err(|_| "bad arrival")?,
        prompt: prompt.parse().map_err(|_| "bad prompt length")?,
        output: output.parse().map_err(|_| "bad output length")?,
        cap: cap.parse().map_err(|_| "bad output cap")?,
        interactive: match priority {
            "I" => true,
            "B" => false,
            _ => return Err("expected I or B"),
        },
    };
    job.validate()?;
    Ok((name, job))
}

/// Parse the reference's unquoted format, retaining first appearance order.
pub fn parse(data: &str) -> Result<Vec<Case>, Error> {
    if data.len() > MAX_BYTES {
        return Err(Error::Limit("CSV exceeds 1 MiB".into()));
    }
    let mut cases = Vec::<Case>::new();
    for (index, line) in data.lines().map(str::trim).enumerate() {
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (name, job) =
            row(line).map_err(|e| Error::Invalid(format!("line {}: {e}", index + 1)))?;
        if let Some(case) = cases.iter_mut().find(|c| c.name == name) {
            if case.jobs.len() == 8 {
                return Err(Error::Limit(format!("case {name} exceeds 8 jobs")));
            }
            case.jobs.push(job);
        } else {
            if cases.len() == 128 {
                return Err(Error::Limit("over 128 cases".into()));
            }
            cases.push(Case {
                name: name.into(),
                jobs: vec![job],
            });
        }
    }
    if cases.is_empty() {
        return Err(Error::Invalid("empty workload".into()));
    }
    Ok(cases)
}
