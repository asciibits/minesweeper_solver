use std::fmt::{self, Display};

use colored::Colorize;

use crate::{CellValue, InferredValue, MineField};

struct ColoredField<'a>(&'a MineField);

impl Display for ColoredField<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        print_field(self.0, f)
    }
}

impl MineField {
    /// Returns a lazy ANSI-colored [`Display`] formatter for this [`MineField`].
    pub fn colored(&self) -> impl Display + '_ {
        ColoredField(self)
    }
}

fn print_field(field: &MineField, buf: &mut fmt::Formatter<'_>) -> fmt::Result {
    // get the current partitions
    print_pre_header(field, buf)?;
    print_header(field, buf)?;
    print_row(field, 1, buf)?;
    for row in 2..field.height_with_border - 1 {
        print_separator(field, row, buf)?;
        print_row(field, row, buf)?;
    }
    print_footer(field, buf)?;

    Ok(())
}

/// Writes a single board row (prefixed by its starting linear cell index) and its cell values.
fn print_row(field: &MineField, row: u32, buf: &mut fmt::Formatter<'_>) -> fmt::Result {
    if field.dimensions().width() == 0 {
        return Ok(());
    }

    let width = field.width_with_border;
    write!(buf, "{:4} ", row * width)?;
    for col in 1..width {
        let idx = (col + row * width) as usize;
        if col == 1 || !field.cells[idx - 1].value.is_wall() || !field.cells[idx].value.is_wall() {
            write!(buf, "{}", "│ ".bold())?;
        } else {
            write!(buf, "{}", "  ".on_white())?;
        }
        let cell = field.cells[idx].value;
        let (user_value, inferred) = cell.into_user_state(None);
        let printable = match (user_value, inferred) {
            (CellValue::Unknown, InferredValue::None) => " ".on_bright_black(),
            (CellValue::Unknown, InferredValue::Mine(_)) => " ".on_bright_red(),
            (CellValue::Unknown, InferredValue::Safe(_)) => " ".on_green(),
            (CellValue::Mine, _) => " ".on_bright_red(),
            (CellValue::Wall, _) => " ".on_white(),
            (CellValue::Opened(c), _) => match c {
                1 => "1".bright_blue().bold(),
                2 => "2".green().bold(),
                3 => "3".red().bold(),
                4 => "4".purple().bold(),
                5 => "5".yellow().bold(),
                6 => "6".cyan().bold(),
                7 => "7".bright_white().bold(),
                8 => "8".bright_black().bold(),
                _ => " ".clear().bold(),
            },
        };

        write!(buf, "{printable}")?;

        if col == width - 1
            || !field.cells[idx].value.is_wall()
            || !field.cells[idx + 1].value.is_wall()
        {
            write!(buf, "{}", " ".bold())?;
        } else {
            write!(buf, "{}", " ".on_white())?;
        }
    }
    writeln!(buf, "{}", "│".bold())?;
    Ok(())
}

/// Writes the column coordinate header above the top border.
fn print_pre_header(field: &MineField, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    if field.width_with_border == 0 {
        return Ok(());
    }
    write!(f, "      ")?;
    for i in 1..field.width_with_border {
        write!(f, "{:^4}", i)?;
    }
    writeln!(f)?;
    Ok(())
}

/// Writes the top Unicode box border (`┌───┬───┐`).
fn print_header(field: &MineField, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let width = field.width_with_border;
    if width <= 1 {
        return Ok(());
    }

    write!(f, "     ")?;
    write!(f, "{}", "┌───".bold())?;
    for i in width as usize + 2..2 * width as usize {
        if field.cells[i - 1].value.is_wall() && field.cells[i].value.is_wall() {
            write!(f, "{}", "────".bold())?;
        } else {
            write!(f, "{}", "┬───".bold())?;
        }
    }
    writeln!(f, "{}", "┐".bold())?;
    Ok(())
}
/// Writes an interior row separator (`├───┼───┤`).
fn print_separator(field: &MineField, row: u32, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let width = field.width_with_border;
    if width == 0 {
        return Ok(());
    }

    write!(f, "     ")?;
    let mut idx = row as usize * width as usize + 1;
    if field.cells[idx - width as usize].value.is_wall() && field.cells[idx].value.is_wall() {
        let post_bold = if field.cells[idx - width as usize + 1].value.is_wall()
            && field.cells[idx + 1].value.is_wall()
        {
            " ".on_white()
        } else {
            " ".bold()
        };
        write!(f, "{}{}{}", "│ ".bold(), " ".on_white(), post_bold)?;
    } else {
        write!(f, "{}", "├───".bold())?;
    }
    for col in 2..width as usize {
        idx += 1;
        let nw = field.cells[idx - width as usize - 1].value.is_wall();
        let ne = field.cells[idx - width as usize].value.is_wall();
        let sw = field.cells[idx - 1].value.is_wall();
        let se = field.cells[idx].value.is_wall();
        let post_bold = if col < width as usize - 1
            && ne
            && se
            && field.cells[idx - width as usize + 1].value.is_wall()
            && field.cells[idx + 1].value.is_wall()
        {
            " ".on_white()
        } else {
            " ".bold()
        };
        let lines = match (nw, ne, sw, se) {
            (false, false, false, false) => ("┼".bold(), "─".bold(), "─".bold(), "─".bold()),
            (false, false, false, true) => ("┼".bold(), "─".bold(), "─".bold(), "─".bold()),
            (false, false, true, false) => ("┼".bold(), "─".bold(), "─".bold(), "─".bold()),
            (false, false, true, true) => ("┴".bold(), "─".bold(), "─".bold(), "─".bold()),
            (false, true, false, false) => ("┼".bold(), "─".bold(), "─".bold(), "─".bold()),
            (false, true, false, true) => ("┤".bold(), " ".bold(), " ".on_white(), post_bold),
            (false, true, true, false) => ("┼".bold(), "─".bold(), "─".bold(), "─".bold()),
            (false, true, true, true) => ("┘".bold(), " ".bold(), " ".on_white(), post_bold),
            (true, false, false, false) => ("┼".bold(), "─".bold(), "─".bold(), "─".bold()),
            (true, false, false, true) => ("┼".bold(), "─".bold(), "─".bold(), "─".bold()),
            (true, false, true, false) => ("├".bold(), "─".bold(), "─".bold(), "─".bold()),
            (true, false, true, true) => ("└".bold(), "─".bold(), "─".bold(), "─".bold()),
            (true, true, false, false) => ("┬".bold(), "─".bold(), "─".bold(), "─".bold()),
            (true, true, false, true) => ("┐".bold(), " ".bold(), " ".on_white(), post_bold),
            (true, true, true, false) => ("┌".bold(), "─".bold(), "─".bold(), "─".bold()),
            (true, true, true, true) => (" ".on_white(), " ".on_white(), " ".on_white(), post_bold),
        };
        write!(f, "{}{}{}{}", lines.0, lines.1, lines.2, lines.3)?;
    }
    if field.cells[idx - width as usize].value.is_wall() && field.cells[idx].value.is_wall() {
        writeln!(f, "{}", "│".bold())?;
    } else {
        writeln!(f, "{}", "┤".bold())?;
    }
    Ok(())
}

/// Writes the bottom Unicode box border (`└───┴───┘`).
fn print_footer(field: &MineField, f: &mut fmt::Formatter<'_>) -> fmt::Result {
    let width = field.width_with_border;
    if width == 0 {
        return Ok(());
    }

    write!(f, "     ")?;
    write!(f, "{}", "└───".bold())?;
    let idx = field.cells.len() - 2 * width as usize - 2;
    for i in 2..width as usize {
        if field.cells[idx + i].value.is_wall() && field.cells[idx + i + 1].value.is_wall() {
            write!(f, "{}", "────".bold())?;
        } else {
            write!(f, "{}", "┴───".bold())?;
        }
    }
    writeln!(f, "{}", "┘".bold())?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Dimensions;

    #[test]
    fn test_colored_minefield_display() {
        let mut field = MineField::from_spec(
            "1.*@@1
             0123@@
             45678.",
        );
        field.calculate_probabilities();
        let colored = field.colored().to_string();

        // Header contains 1-based column indices (1..=6) and Unicode top border
        assert!(colored.contains(" 1 "));
        assert!(colored.contains(" 6 "));
        assert!(colored.contains("┌───"));
        // Row prefixes equal row * width_with_border (`1 * 7 = 7`, `2 * 7 = 14`, `3 * 7 = 21`)
        assert!(colored.contains("   7 "));
        assert!(colored.contains("  14 "));
        assert!(colored.contains("  21 "));
        // Adjacent mine counts 1..=8 are present in rendered cells
        for digit in '1'..='8' {
            assert!(colored.contains(digit));
        }

        // Empty-interior height (0 rows would fail MineField::new, so test minimum 1x1)
        let small = MineField::new(Dimensions::new(1, 1)).unwrap();
        let small_colored = small.colored().to_string();
        assert!(small_colored.contains("   1 "));
    }
}
