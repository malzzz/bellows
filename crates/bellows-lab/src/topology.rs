use crate::{Error, Mask};
use serde::{Deserialize, Serialize};

/// Decimal strings keep the full registry and hive IDs even in JSON clients.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Die {
    pub metal: usize,
    pub hive: Option<String>,
    pub pci_registry: Option<String>,
    pub accelerator_registry: Option<String>,
    pub budget_gib: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Topology {
    pub(crate) dies: [Die; 4],
}

#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct Layout {
    pub name: &'static str,
    pub masks: Vec<Mask>,
}

impl Topology {
    pub fn dies(&self) -> &[Die; 4] {
        &self.dies
    }
    pub fn reference() -> Result<Self, Error> {
        let dies = serde_json::from_str(include_str!("../fixtures/vega.json"))
            .map_err(|e| Error::Invalid(format!("vega.json: {e}")))?;
        Self::new(dies)
    }

    pub fn new(mut dies: [Die; 4]) -> Result<Self, Error> {
        dies.sort_by_key(|d| d.metal);
        for (i, d) in dies.iter().enumerate() {
            if d.metal != i || !(d.budget_gib > 0. && d.budget_gib <= 32.) {
                return Err(Error::Invalid(
                    "require Metal 0..3 once each with budgets in (0,32] GiB".into(),
                ));
            }
            for id in [&d.hive, &d.pci_registry, &d.accelerator_registry]
                .into_iter()
                .flatten()
            {
                if !id
                    .parse::<u64>()
                    .is_ok_and(|n| n > 0 && n.to_string() == *id)
                {
                    return Err(Error::Invalid(format!("invalid decimal u64 identity {id}")));
                }
            }
            if dies[..i].iter().any(|p| {
                d.pci_registry.is_some() && d.pci_registry == p.pci_registry
                    || d.accelerator_registry.is_some()
                        && d.accelerator_registry == p.accelerator_registry
            }) {
                return Err(Error::Invalid("duplicate registry identity".into()));
            }
            if d.hive.is_some() && dies.iter().filter(|p| p.hive == d.hive).count() > 2 {
                return Err(Error::Invalid("more than two members of a Duo hive".into()));
            }
        }
        Ok(Self { dies })
    }

    pub fn legal(&self, mask: Mask) -> bool {
        match mask {
            1 | 2 | 4 | 8 | 15 => true,
            m if m < 16 && m.count_ones() == 2 => {
                let a = &self.dies[m.trailing_zeros() as usize];
                let b = &self.dies[m.ilog2() as usize];
                a.hive.is_some() && a.hive == b.hive
            }
            _ => false,
        }
    }

    pub fn layouts(&self) -> Vec<Layout> {
        let singles = vec![1, 2, 4, 8];
        let pairs: Vec<_> = (1..15)
            .filter(|m: &u8| m.count_ones() == 2 && self.legal(*m))
            .collect();
        let mut result = vec![Layout {
            name: "4DP1",
            masks: singles.clone(),
        }];
        if pairs.len() == 2 {
            result.push(Layout {
                name: "2TP2",
                masks: pairs.clone(),
            });
        }
        result.push(Layout {
            name: "TP4",
            masks: vec![15],
        });
        for pair in pairs {
            let mut masks: Vec<_> = singles.iter().copied().filter(|m| m & pair == 0).collect();
            masks.push(pair);
            masks.sort();
            let name = if pair < (15 ^ pair) {
                "TP2+2DP1"
            } else {
                "2DP1+TP2"
            };
            result.push(Layout { name, masks });
        }
        result
    }
}
