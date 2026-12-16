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
    aliases: HashMap<String, String>,
    prefix_aliases: Vec<(String, String)>,
}

/// Normalize a DLL name: ASCII lowercase and strip trailing `.dll` if present.
#[must_use]
pub fn normalize_module_name(module: &str) -> String {
    let lower = module.trim().to_ascii_lowercase();
    lower.strip_suffix(".dll").unwrap_or(&lower).to_string()
}

impl ExportRegistry {
    /// Create an empty [`ExportRegistry`] with standard Win32 core module aliases
    /// (`kernel32` and `api-ms-win-core-*` -> `kernelbase`).
    #[must_use]
    pub fn new() -> Self {
        let mut reg = Self::default();
        reg.register_alias("kernel32", "kernelbase");
        reg.register_prefix_alias("api-ms-win-core-", "kernelbase");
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

    /// Map `alias_module` to forward unresolved lookups to `target_module`.
    pub fn register_alias(&mut self, alias_module: &str, target_module: &str) {
        self.aliases.insert(
            normalize_module_name(alias_module),
            normalize_module_name(target_module),
        );
    }

    /// Map any module whose normalized name starts with `prefix` to `target_module`.
    pub fn register_prefix_alias(&mut self, prefix: &str, target_module: &str) {
        self.prefix_aliases.push((
            normalize_module_name(prefix),
            normalize_module_name(target_module),
        ));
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
        if let Some(target) = self.aliases.get(&norm)
            && !candidates.contains(target)
        {
            candidates.push(target.clone());
        }
        for (prefix, target) in &self.prefix_aliases {
            if norm.starts_with(prefix) && !candidates.contains(target) {
                candidates.push(target.clone());
            }
        }
        candidates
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

    /// Resolve a single imported symbol to its host function pointer address.
    #[must_use]
    pub fn resolve(&self, module: &str, symbol: &ImportSymbol) -> Option<usize> {
        let key = Self::key_from_symbol(symbol);
        for candidate in self.resolve_module_candidates(module) {
            if let Some(&addr) = self.entries.get(&(candidate, key.clone())) {
                return Some(addr);
            }
        }
        None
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
