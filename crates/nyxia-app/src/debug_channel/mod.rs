//! Opt-in local same-user IPC debug channel for live `--launch` and `--boot-probe` sessions.
//!
//! Disabled by default: when `--debug-channel` is omitted, no listener, thread, or hooks exist.

#[cfg(test)]
mod nonblocking_tests;
mod protocol;
mod server;
mod session;
#[cfg(test)]
mod tests;

pub(crate) use self::server::{DebugChannelServer, ReservedDebugChannel};
#[allow(unused_imports)]
pub(crate) use self::session::{
    BootProbeDebugState, BootProbePhase, DebugDataProvider, DebugSessionView, LaunchDebugHandles,
};

/// Build the default channel name (`nyxia-debug-<pid>`) when `--debug-channel` is passed without
/// an explicit `=NAME`.
#[must_use]
pub(crate) fn default_channel_name() -> String {
    format!("nyxia-debug-{}", std::process::id())
}

/// Resolve the optional `--debug-channel[=NAME]` CLI argument into a validated channel name.
pub(crate) fn resolve_channel_name(opt: Option<Option<&str>>) -> Result<Option<String>, String> {
    let Some(inner) = opt else {
        return Ok(None);
    };
    let name = match inner {
        Some(explicit) => explicit.to_string(),
        None => default_channel_name(),
    };
    nyxia_os::validate_ipc_name(&name)
        .map_err(|err| format!("invalid --debug-channel name: {err}"))?;
    Ok(Some(name))
}
