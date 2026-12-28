//! Infire-inspired dual AdmissionChannel / ControlChannel decoupling.
//!
//! Control commands (cancellations, suspends, resumes, handoffs, thermal/power stops,
//! and shutdown) travel on an independent priority-ordered channel that NEVER blocks
//! behind a saturated AdmissionChannel, and are always drained before any admission.

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Condvar, Mutex};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionError {
    QueueFull,
    Closed,
}

impl fmt::Display for AdmissionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QueueFull => write!(f, "admission channel full"),
            Self::Closed => write!(f, "admission channel closed"),
        }
    }
}

impl std::error::Error for AdmissionError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ControlError {
    Closed,
}

impl fmt::Display for ControlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Closed => write!(f, "control channel closed"),
        }
    }
}

impl std::error::Error for ControlError {}

/// Priority rank for control commands (higher number = higher urgency).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ControlPriority {
    Normal = 10,
    Resume = 20,
    ThermalResume = 25,
    Handoff = 30,
    Drain = 35,
    Suspend = 40,
    Cancel = 50,
    ThermalPowerStop = 90,
    Shutdown = 100,
}

pub trait PrioritizedControl {
    fn priority(&self) -> ControlPriority;
}

#[derive(Debug)]
struct AdmissionInner<T> {
    capacity: usize,
    closed: bool,
    queue: VecDeque<T>,
    enqueued: u64,
    rejected_full: u64,
    drained: u64,
}

/// Bounded request admission channel providing immediate backpressure without stalling control.
#[derive(Debug)]
pub struct AdmissionChannel<T> {
    inner: Arc<Mutex<AdmissionInner<T>>>,
}

impl<T> Clone for AdmissionChannel<T> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdmissionStats {
    pub len: usize,
    pub capacity: usize,
    pub closed: bool,
    pub enqueued: u64,
    pub rejected_full: u64,
    pub drained: u64,
}

impl<T> AdmissionChannel<T> {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity > 0, "AdmissionChannel capacity must be > 0");
        Self {
            inner: Arc::new(Mutex::new(AdmissionInner {
                capacity,
                closed: false,
                queue: VecDeque::with_capacity(capacity),
                enqueued: 0,
                rejected_full: 0,
                drained: 0,
            })),
        }
    }

    pub fn try_submit(&self, item: T) -> Result<(), (AdmissionError, T)> {
        let mut guard = self.inner.lock().expect("admission mutex poisoned");
        if guard.closed {
            return Err((AdmissionError::Closed, item));
        }
        if guard.queue.len() >= guard.capacity {
            guard.rejected_full += 1;
            return Err((AdmissionError::QueueFull, item));
        }
        guard.queue.push_back(item);
        guard.enqueued += 1;
        Ok(())
    }

    pub fn try_pop(&self) -> Option<T> {
        let mut guard = self.inner.lock().expect("admission mutex poisoned");
        let item = guard.queue.pop_front();
        if item.is_some() {
            guard.drained += 1;
        }
        item
    }

    pub fn drain_up_to(&self, max_items: usize) -> Vec<T> {
        let mut guard = self.inner.lock().expect("admission mutex poisoned");
        let take = max_items.min(guard.queue.len());
        let mut out = Vec::with_capacity(take);
        for _ in 0..take {
            if let Some(item) = guard.queue.pop_front() {
                guard.drained += 1;
                out.push(item);
            }
        }
        out
    }

    pub fn push_front_requeue(&self, item: T) {
        let mut guard = self.inner.lock().expect("admission mutex poisoned");
        guard.queue.push_front(item);
    }

    pub fn retain<F>(&self, mut pred: F) -> usize
    where
        F: FnMut(&T) -> bool,
    {
        let mut guard = self.inner.lock().expect("admission mutex poisoned");
        let before = guard.queue.len();
        guard.queue.retain(|x| pred(x));
        before - guard.queue.len()
    }

    pub fn close(&self) {
        let mut guard = self.inner.lock().expect("admission mutex poisoned");
        guard.closed = true;
    }

    pub fn stats(&self) -> AdmissionStats {
        let guard = self.inner.lock().expect("admission mutex poisoned");
        AdmissionStats {
            len: guard.queue.len(),
            capacity: guard.capacity,
            closed: guard.closed,
            enqueued: guard.enqueued,
            rejected_full: guard.rejected_full,
            drained: guard.drained,
        }
    }

    pub fn is_full(&self) -> bool {
        let guard = self.inner.lock().expect("admission mutex poisoned");
        guard.queue.len() >= guard.capacity
    }

    pub fn len(&self) -> usize {
        let guard = self.inner.lock().expect("admission mutex poisoned");
        guard.queue.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[derive(Debug)]
struct ControlEntry<C> {
    seq: u64,
    priority: ControlPriority,
    cmd: C,
}

#[derive(Debug)]
struct ControlInner<C> {
    closed: bool,
    next_seq: u64,
    queue: Vec<ControlEntry<C>>,
    sent: u64,
    drained: u64,
}

/// Dedicated high-priority control channel that never blocks behind full admission.
#[derive(Debug)]
pub struct ControlChannel<C> {
    inner: Arc<(Mutex<ControlInner<C>>, Condvar)>,
}

impl<C> Clone for ControlChannel<C> {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ControlStats {
    pub pending: usize,
    pub closed: bool,
    pub sent: u64,
    pub drained: u64,
}

impl<C: PrioritizedControl> ControlChannel<C> {
    pub fn new() -> Self {
        Self {
            inner: Arc::new((
                Mutex::new(ControlInner {
                    closed: false,
                    next_seq: 0,
                    queue: Vec::new(),
                    sent: 0,
                    drained: 0,
                }),
                Condvar::new(),
            )),
        }
    }

    pub fn send(&self, cmd: C) -> Result<(), (ControlError, C)> {
        let (lock, cv) = &*self.inner;
        let mut guard = lock.lock().expect("control mutex poisoned");
        if guard.closed {
            return Err((ControlError::Closed, cmd));
        }
        let seq = guard.next_seq;
        guard.next_seq += 1;
        let priority = cmd.priority();
        guard.queue.push(ControlEntry { seq, priority, cmd });
        guard.sent += 1;
        cv.notify_one();
        Ok(())
    }

    /// Drain all pending control commands in strict `(priority DESC, FIFO seq ASC)` order.
    pub fn drain_prioritized(&self) -> Vec<C> {
        let (lock, _) = &*self.inner;
        let mut guard = lock.lock().expect("control mutex poisoned");
        if guard.queue.is_empty() {
            return Vec::new();
        }
        let mut entries = std::mem::take(&mut guard.queue);
        guard.drained += entries.len() as u64;
        drop(guard);

        entries.sort_by(|a, b| b.priority.cmp(&a.priority).then_with(|| a.seq.cmp(&b.seq)));
        entries.into_iter().map(|e| e.cmd).collect()
    }

    pub fn close(&self) {
        let (lock, cv) = &*self.inner;
        let mut guard = lock.lock().expect("control mutex poisoned");
        guard.closed = true;
        cv.notify_all();
    }

    pub fn stats(&self) -> ControlStats {
        let (lock, _) = &*self.inner;
        let guard = lock.lock().expect("control mutex poisoned");
        ControlStats {
            pending: guard.queue.len(),
            closed: guard.closed,
            sent: guard.sent,
            drained: guard.drained,
        }
    }

    pub fn is_empty(&self) -> bool {
        let (lock, _) = &*self.inner;
        lock.lock()
            .expect("control mutex poisoned")
            .queue
            .is_empty()
    }
}

impl<C: PrioritizedControl> Default for ControlChannel<C> {
    fn default() -> Self {
        Self::new()
    }
}
