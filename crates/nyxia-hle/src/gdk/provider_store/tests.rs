use std::mem::size_of;

use super::super::common::{
    IID_XSTORE_DURABLES, IID_XSTORE_PROVIDER, PROVIDER_XSTORE, format_mixed_endian_guid,
};
use super::XStoreGameLicense;

#[test]
fn xstore_guids_format_to_expected_strings() {
    assert_eq!(
        format_mixed_endian_guid(&PROVIDER_XSTORE),
        "{0DD112AC-7C24-448C-B92B-3960FB5BD30C}"
    );
    assert_eq!(
        format_mixed_endian_guid(&IID_XSTORE_PROVIDER),
        "{B09D803C-2414-4A05-82C6-66DFDC9E9A44}"
    );
    assert_eq!(
        format_mixed_endian_guid(&IID_XSTORE_DURABLES),
        "{2D42FEA5-E71D-4B76-97CD-C50AFBB3AE5D}"
    );
}

#[test]
fn game_license_round_trips_through_le_bytes() {
    let license = XStoreGameLicense::offline_active();
    let bytes = license.to_le_bytes();
    assert_eq!(bytes.len(), size_of::<XStoreGameLicense>());
    assert_eq!(XStoreGameLicense::from_le_bytes(&bytes), Some(license));
    assert_eq!(XStoreGameLicense::from_le_bytes(&bytes[..16]), None);
}
