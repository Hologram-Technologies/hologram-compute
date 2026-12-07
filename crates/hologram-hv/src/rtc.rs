//! The CMOS clock (MC146818), read-only: where a guest with no paravirtual clock reads the date.
//!
//! Under KVM the guest takes the wall clock from `kvm-clock`. Under the Windows Hypervisor
//! Platform it has no such source, so it reads ports `0x70`/`0x71`, and with nothing there
//! Linux spends over a second retrying before it gives up and starts in 1970. This answers the
//! reads: the date in BCD, 24-hour, never mid-update. Writes to the clock are ignored (the host
//! owns the time).

/// The register a read of port `0x71` returns after `index` was written to port `0x70`, at
/// `unix` seconds since 1970 (UTC).
#[must_use]
pub fn read(index: u8, unix: u64) -> u8 {
    let (days, secs) = (unix / 86_400, unix % 86_400);
    let (year, month, day) = civil(days);
    let bcd = |v: u64| (((v / 10) << 4) | (v % 10)) as u8;
    match index & 0x7f {
        0x00 => bcd(secs % 60),
        0x02 => bcd(secs / 60 % 60),
        0x04 => bcd(secs / 3600),
        // Day of week, 1 = Sunday; 1970-01-01 was a Thursday.
        0x06 => ((days + 4) % 7 + 1) as u8,
        0x07 => bcd(day),
        0x08 => bcd(month),
        0x09 => bcd(year % 100),
        // Status A: no update in progress, the standard divider.
        0x0a => 0x26,
        // Status B: 24-hour, BCD.
        0x0b => 0x02,
        // Status D: the clock's battery is good.
        0x0d => 0x80,
        0x32 => bcd(year / 100),
        _ => 0,
    }
}

/// The civil date (year, month, day) of a day count since 1970-01-01.
fn civil(days: u64) -> (u64, u64, u64) {
    // Days since 0000-03-01, in 400-year eras (Howard Hinnant's algorithm, unsigned form).
    let z = days + 719_468;
    let era = z / 146_097;
    let doe = z - era * 146_097;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let day = doy - (153 * mp + 2) / 5 + 1;
    let month = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = yoe + era * 400 + u64::from(month <= 2);
    (year, month, day)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn date(unix: u64) -> [u8; 7] {
        [0x32, 0x09, 0x08, 0x07, 0x04, 0x02, 0x00].map(|i| read(i, unix))
    }

    #[test]
    fn dates_read_in_bcd() {
        assert_eq!(date(0), [0x19, 0x70, 0x01, 0x01, 0x00, 0x00, 0x00]);
        // 2026-12-07 14:21:09 UTC
        assert_eq!(
            date(1_796_653_269),
            [0x20, 0x26, 0x12, 0x07, 0x14, 0x21, 0x09]
        );
        // A leap day, and the last second of a year.
        assert_eq!(date(1_709_164_800)[..4], [0x20, 0x24, 0x02, 0x29]);
        assert_eq!(
            date(1_735_689_599),
            [0x20, 0x24, 0x12, 0x31, 0x23, 0x59, 0x59]
        );
        assert_eq!(read(0x06, 0), 5);
    }

    #[test]
    fn never_mid_update_and_in_bcd_mode() {
        assert_eq!(read(0x0a, 12345) & 0x80, 0);
        assert_eq!(read(0x0b, 12345), 0x02);
        assert_eq!(read(0x8a, 12345) & 0x80, 0); // the NMI-mask bit of the index is ignored
    }
}
