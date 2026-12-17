//! Clean-room HLE export registry mapping normalized Win64 module imports
//! to host `extern "win64"` thunk addresses.

use std::collections::HashMap;

use crate::pe::{ImportModule, ImportSymbol};

/// Normalized import lookup key inside a module.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum ExportKey {
    /// Exported ASCII symbol name (exact-case Win32 symbol convention).
    Name(String),
    /// Exported 16-bit ordinal.
    Ordinal(u16),
}

/// Registry mapping `(normalized_module, ExportKey) -> usize` host thunk pointers.
#[derive(Debug, Clone, Default)]
pub struct ExportRegistry {
    entries: HashMap<(String, ExportKey), usize>,
    aliases: HashMap<String, Vec<String>>,
    prefix_aliases: Vec<(String, String)>,
}

/// Normalize a DLL name: ASCII lowercase and strip trailing `.dll` if present.
#[must_use]
pub fn normalize_module_name(module: &str) -> String {
    let lower = module.trim().to_ascii_lowercase();
    lower.strip_suffix(".dll").unwrap_or(&lower).to_string()
}

impl ExportRegistry {
    /// Create an empty [`ExportRegistry`] with standard Win32/API-Set/CRT module aliases.
    #[must_use]
    pub fn new() -> Self {
        let mut reg = Self::default();
        reg.register_alias("kernel32", "kernelbase");
        reg.register_alias("kernelbase", "kernel32");
        reg.register_prefix_alias("api-ms-win-core-com-", "ole32");
        reg.register_prefix_alias("api-ms-win-core-com-", "combase");
        reg.register_prefix_alias("api-ms-win-core-winrt-", "combase");
        reg.register_prefix_alias("api-ms-win-core-registry-", "advapi32");
        reg.register_prefix_alias("api-ms-win-core-", "kernelbase");
        reg.register_prefix_alias("api-ms-win-core-", "kernel32");
        reg.register_prefix_alias("api-ms-win-crt-", "ucrtbase");
        reg.register_prefix_alias("api-ms-win-eventing-", "advapi32");
        reg.register_prefix_alias("api-ms-win-security-", "advapi32");
        reg.register_prefix_alias("api-ms-win-security-", "kernelbase");
        reg.register_prefix_alias("api-ms-win-security-", "kernel32");
        reg.register_prefix_alias("ext-ms-win-rtcore-ntuser-", "user32");
        reg.register_alias("vcruntime140_1", "vcruntime140");
        reg.register_alias("vcruntime140_1", "ucrtbase");
        reg.register_alias("msvcp140", "vcruntime140");
        reg.register_alias("msvcp140", "ucrtbase");
        reg.register_alias("vcruntime140", "ucrtbase");
        reg
    }

    /// Create an empty [`ExportRegistry`] without any default aliases.
    #[must_use]
    pub fn empty_unaliased() -> Self {
        Self::default()
    }

    /// Register a named host thunk pointer for `module` (`"kernelbase.dll"` or `"kernelbase"`).
    pub fn register_fn(&mut self, module: &str, symbol: &str, addr: usize) {
        let norm_mod = normalize_module_name(module);
        self.entries
            .insert((norm_mod, ExportKey::Name(symbol.to_string())), addr);
    }

    /// Register an ordinal host thunk pointer for `module`.
    pub fn register_ordinal(&mut self, module: &str, ordinal: u16, addr: usize) {
        let norm_mod = normalize_module_name(module);
        self.entries
            .insert((norm_mod, ExportKey::Ordinal(ordinal)), addr);
    }

    /// Iterate mutably over all registered thunk addresses in this registry.
    pub fn addresses_mut(&mut self) -> impl Iterator<Item = &mut usize> {
        self.entries.values_mut()
    }

    /// Map `alias_module` to forward unresolved lookups to `target_module`.
    pub fn register_alias(&mut self, alias_module: &str, target_module: &str) {
        let alias = normalize_module_name(alias_module);
        let target = normalize_module_name(target_module);
        let list = self.aliases.entry(alias).or_default();
        if !list.contains(&target) {
            list.push(target);
        }
    }

    /// Map any module whose normalized name starts with `prefix` to `target_module`.
    pub fn register_prefix_alias(&mut self, prefix: &str, target_module: &str) {
        let norm_prefix = normalize_module_name(prefix);
        let norm_target = normalize_module_name(target_module);
        if !self
            .prefix_aliases
            .iter()
            .any(|(p, t)| p == &norm_prefix && t == &norm_target)
        {
            self.prefix_aliases.push((norm_prefix, norm_target));
        }
    }

    fn key_from_symbol(symbol: &ImportSymbol) -> ExportKey {
        match symbol {
            ImportSymbol::Name { name, .. } => ExportKey::Name(name.clone()),
            ImportSymbol::Ordinal(ord) => ExportKey::Ordinal(*ord),
        }
    }

    fn resolve_module_candidates(&self, raw_module: &str) -> Vec<String> {
        let norm = normalize_module_name(raw_module);
        let mut candidates = vec![norm.clone()];
        if let Some(targets) = self.aliases.get(&norm) {
            for target in targets {
                if !candidates.contains(target) {
                    candidates.push(target.clone());
                }
            }
        }
        for (prefix, target) in &self.prefix_aliases {
            if norm.starts_with(prefix) && !candidates.contains(target) {
                candidates.push(target.clone());
            }
        }
        candidates
    }

    /// Return the primary redirected target module name if `raw_module` matches an alias or API-Set rule.
    #[must_use]
    pub fn redirect_target_hint(&self, raw_module: &str) -> Option<String> {
        let norm = normalize_module_name(raw_module);
        self.resolve_module_candidates(raw_module)
            .into_iter()
            .find(|c| c != &norm)
    }

    /// Resolve `raw_module` (including aliases like `kernel32` or `api-ms-win-core-*`)
    /// to the canonical module name that owns registered exports, if any.
    #[must_use]
    pub fn resolve_host_module(&self, raw_module: &str) -> Option<String> {
        for candidate in self.resolve_module_candidates(raw_module) {
            if self.entries.keys().any(|(m, _)| m == &candidate) {
                return Some(candidate);
            }
        }
        None
    }

    /// Resolve a single imported symbol to `(canonical_module, host_ptr)`.
    #[must_use]
    pub fn resolve_with_target(
        &self,
        module: &str,
        symbol: &ImportSymbol,
    ) -> Option<(String, usize)> {
        let key = Self::key_from_symbol(symbol);
        for candidate in self.resolve_module_candidates(module) {
            if let Some(&addr) = self.entries.get(&(candidate.clone(), key.clone())) {
                return Some((candidate, addr));
            }
        }
        None
    }

    /// Resolve a single imported symbol to its host function pointer address.
    #[must_use]
    pub fn resolve(&self, module: &str, symbol: &ImportSymbol) -> Option<usize> {
        self.resolve_with_target(module, symbol)
            .map(|(_, addr)| addr)
    }

    /// Return every unresolved `(module, symbol)` pair across `imports`.
    #[must_use]
    pub fn find_unresolved(&self, imports: &[ImportModule]) -> Vec<(String, String)> {
        let mut missing = Vec::new();
        for module in imports {
            for entry in &module.entries {
                if self.resolve(&module.name, &entry.symbol).is_none() {
                    missing.push((module.name.clone(), entry.symbol.display_name()));
                }
            }
        }
        missing
    }

    /// Total number of registered `(module, symbol)` entries.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no exports are registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
