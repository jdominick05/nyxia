use super::*;

#[test]
fn nested_run_guest_entry_disarms_and_restores_fault_recovery() {
    assert!(!GUEST_FAULT_RECOVERY_ARMED.with(|c| c.get()));
    let outcome = run_guest_entry_catching_faults(|| {
        assert!(GUEST_FAULT_RECOVERY_ARMED.with(|c| c.get()));
        let inner = run_guest_entry(|| {
            assert!(!GUEST_FAULT_RECOVERY_ARMED.with(|c| c.get()));
            123
        });
        assert_eq!(inner, 123);
        assert!(GUEST_FAULT_RECOVERY_ARMED.with(|c| c.get()));
        456
    });
    assert_eq!(outcome, GuestEntryOutcome::Exited(456));
    assert!(!GUEST_FAULT_RECOVERY_ARMED.with(|c| c.get()));
}
