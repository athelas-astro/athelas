#pragma once

#include <algorithm>
#include <expected>
#include <fstream>
#include <limits>
#include <ranges>
#include <string>
#include <string_view>
#include <vector>

#include "utils/error.hpp"

namespace athelas::io {

/**
 * @class Parser
 * @brief A modern C++23 CSV parser with robust parsing capabilities and
 * flexible data extraction
 *
 * The Parser class provides comprehensive CSV parsing functionality with
 * support for various delimiters, quoted fields, escape sequences, and
 * Python-friendly comment headers.
 *
 * @details
 * Key Features:
 * - **Generic parsing**: Handles any number of columns and various delimiters
 * - **Header support**: Automatically separates headers from data rows
 * - **Robust field parsing**: Correctly handles quoted fields, escaped quotes,
 * and embedded delimiters
 * - **Python-friendly**: Header must begin with '#'.
 * - **Type-safe extraction**: Template-based column extraction with automatic
 * type conversion
 * - **Modern C++23**: Uses std::expected, std::ranges, std::views for clean,
 * functional code
 * - **Memory efficient**: Provides lazy-evaluated views for large datasets
 * - **Error handling**: Comprehensive error reporting without exceptions
 *
 * @example Basic Parser usage
 * @code{.cpp}
 * // Parse from file
 * auto result = Parser::parse_file("data.csv");
 * if (result) {
 *     for (const auto& row : result->rows) {
 *         std::cout << row[0] << ", " << row[1] << std::endl;
 *     }
 * }
 *
 * // Parse from string with custom delimiter
 * std::string csv_data = "Name Age City\nJohn 30 NYC\nJane 25 LA";
 * auto space_result = Parser::parse_string(csv_data, ' ');
 *
 * // Extract typed columns
 * auto names = extract_column_by_name<std::string>(*space_result, "Name");
 * auto ages = extract_column_by_name<int>(*space_result, "Age");
 * @endcode
 *
 * @example Advanced Parser usage with Ranges
 * @code{.cpp}
 * auto result = Parser::parse_file("luminosities.csv");
 * if (result) {
 *     // Lazy evaluation - only processes when iterated
 *     auto lum_view = extract_column_view_by_index<double>(*result, 3);
 *     auto bright = lum_view
 *                 | std::views::filter([](double lum) { return lum > 1.0e42; })
 *                 | std::views::take(10);
 *
 *     for (const auto& lum : bright) {
 *         std::cout << lum << std::endl;
 *     }
 * }
 * @endcode
 */
class Parser {
 public:
  /**
   * @struct Row
   * @brief Holds a single row of parsed data.
   */
  struct Row {
    std::vector<std::string> columns;

    /**
     * @brief Access column by index
     * @param index 0-index column
     * @return const std::string& reference to column value or empty
     */
    auto operator[](size_t index) const -> const std::string & {
      return index < columns.size() ? columns[index] : empty_string;
    }

    [[nodiscard]] auto size() const noexcept -> size_t {
      return columns.size();
    }
    [[nodiscard]] auto empty() const noexcept -> bool {
      return columns.empty();
    }

    [[nodiscard]] auto begin() const noexcept { return columns.begin(); }
    [[nodiscard]] auto end() const { return columns.end(); }

   private:
    static inline const std::string empty_string{};
  };

  /**
   * @struct ParseResult
   * @brief Containr for parsed data with headers and rows
   */
  struct ParseResult {
    std::vector<std::string> headers;
    std::vector<Row> rows;
  };

  /**
   * @enum ParseError
   * @brief Error codes for parser failures.
   */
  enum class ParseError { FileNotFound, InvalidFormat, EmptyFile };

  // Parse from file
  static auto parse_file(const std::string &filename, char delimiter = ' ',
                         char quote_char = '"')
      -> std::expected<ParseResult, ParseError> {
    std::ifstream file(filename);
    if (!file.is_open()) {
      return std::unexpected(ParseError::FileNotFound);
    }

    std::string content((std::istreambuf_iterator<char>(file)),
                        std::istreambuf_iterator<char>());

    if (content.empty()) {
      return std::unexpected(ParseError::EmptyFile);
    }

    return parse_string(content, delimiter, quote_char);
  }

  // Parse from string
  static auto parse_string(const std::string &csv_content, char delimiter = ' ',
                           char quote_char = '"')
      -> std::expected<ParseResult, ParseError> {
    if (csv_content.empty()) {
      return std::unexpected(ParseError::EmptyFile);
    }

    ParseResult result;
    auto lines = csv_content | std::views::split('\n') |
                 std::views::transform([](auto &&range) {
                   return std::string_view{range.begin(), range.end()};
                 }) |
                 std::views::filter([](std::string_view line) {
                   return !line.empty() && line != "\r";
                 });

    bool first_line = true;
    for (auto line : lines) {
      // Remove carriage return if present
      if (!line.empty() && line.back() == '\r') {
        line.remove_suffix(1);
      }

      if (first_line) {
        first_line = false;

        // Determine if this is a header line by inspecting the raw line.
        auto raw = trim_view(line);
        bool is_header = (!raw.empty() && raw.front() == '#');

        if (!is_header) {
          // Not a header: parse as data row
          auto parsed_row = parse_line(line, delimiter, quote_char);
          result.rows.emplace_back(Row{std::move(parsed_row)});
          continue;
        }

        // Strip leading '#'+whitespace from the raw line before parsing
        // Advance past any leading whitespace
        size_t start = 0;
        while (start < line.size() &&
               (line[start] == ' ' || line[start] == '\t')) {
          ++start;
        }
        // If there is a '#', skip it
        if (start < line.size() && line[start] == '#') {
          ++start;
        }
        // Skip whitespace after '#'
        while (start < line.size() &&
               (line[start] == ' ' || line[start] == '\t')) {
          ++start;
        }
        // Create a view of the remainder for header parsing
        std::string_view header_view = line.substr(start);
        auto headers = parse_line(header_view, delimiter, quote_char);
        result.headers = std::move(headers);
      } else {
        auto parsed_row = parse_line(line, delimiter, quote_char);
        result.rows.emplace_back(Row{std::move(parsed_row)});
      }
    }

    return result;
  }

 private:
  static auto parse_line(std::string_view line, char delimiter, char quote_char)
      -> std::vector<std::string> {
    // Remove leading/trailing whitespace from line
    line = trim_view(line);

    std::vector<std::string> fields;
    std::string current_field;
    bool in_quotes = false;
    bool quote_encountered = false;

    for (size_t i = 0; i < line.size(); ++i) {
      char ch = line[i];

      if (ch == quote_char) {
        if (!in_quotes) {
          in_quotes = true;
          quote_encountered = true;
        } else if (i + 1 < line.size() && line[i + 1] == quote_char) {
          // Escaped quote
          current_field += quote_char;
          ++i; // Skip next quote
        } else {
          in_quotes = false;
        }
      } else if (ch == delimiter && !in_quotes) {
        // Trim whitespace only if field wasn't quoted
        if (!quote_encountered) {
          current_field = trim(current_field);
        }
        fields.push_back(std::move(current_field));
        current_field.clear();
        quote_encountered = false;
      } else {
        current_field += ch;
      }
    }

    // Add the last field
    if (!quote_encountered) {
      current_field = trim(current_field);
    }
    fields.push_back(std::move(current_field));

    return fields;
  }

  static auto trim(const std::string &str) -> std::string {
    auto start = str.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) {
      return "";
    }

    auto end = str.find_last_not_of(" \t\r\n");
    return str.substr(start, end - start + 1);
  }

  // trim leading and trailing whitespace
  static auto trim_view(std::string_view str) -> std::string_view {
    auto start = str.find_first_not_of(" \t\r\n");
    if (start == std::string_view::npos) {
      return "";
    }

    auto end = str.find_last_not_of(" \t\r\n");
    return str.substr(start, end - start + 1);
  }
}; // Parser

// --- Utility functions for extracting columns into containers ---
// TODO(astrobarker): Could be nice to make a "loadtxt" style wrapper
// that loads and gets.

/**
 * @brief Convert one field to T, or throw.
 *
 * The whole field must convert. A field that does not convert, or that has
 * text after the number (for example "1.5e33abc", or "26.0" for an integer),
 * is an error.
 */
template <typename T>
auto convert_field(const std::string &field, const size_t row_index,
                   const size_t column_index) -> T {
  if constexpr (std::is_same_v<T, std::string>) {
    return field;
  } else {
    static_assert(std::is_arithmetic_v<T>,
                  "Parser columns must be std::string or arithmetic");
    const auto fail = [&]() {
      throw_athelas_error(
          "Parser: invalid " +
          std::string(std::is_integral_v<T> ? "integer" : "numeric") +
          " value '" + field + "' in data row " + std::to_string(row_index) +
          ", column " + std::to_string(column_index) + ".");
    };
    size_t parsed = 0;
    try {
      if constexpr (std::is_integral_v<T>) {
        const long long value = std::stoll(field, &parsed);
        if (parsed != field.size() ||
            value < static_cast<long long>(std::numeric_limits<T>::min()) ||
            value > static_cast<long long>(std::numeric_limits<T>::max())) {
          fail();
        }
        return static_cast<T>(value);
      } else {
        const double value = std::stod(field, &parsed);
        if (parsed != field.size()) {
          fail();
        }
        return static_cast<T>(value);
      }
    } catch (const std::logic_error &) {
      // std::invalid_argument and std::out_of_range from stoll / stod.
      fail();
    }
    return T{};
  }
}

/**
 * @brief Extract one column, converted to T.
 *
 * Throws if a row has no field at column_index or if a field does not
 * convert (see convert_field).
 */
template <typename T = std::string>
auto get_column_by_index(const Parser::ParseResult &data, size_t column_index)
    -> std::vector<T> {
  std::vector<T> column;
  column.reserve(data.rows.size());

  for (size_t row_index = 0; row_index < data.rows.size(); ++row_index) {
    const auto &row = data.rows[row_index];
    if (column_index >= row.size()) {
      throw_athelas_error("Parser: data row " + std::to_string(row_index) +
                          " has no column " + std::to_string(column_index) +
                          ".");
    }
    column.push_back(
        convert_field<T>(row[column_index], row_index, column_index));
  }
  return column;
}

// Gets a column by name.
// Find hheader index with given name, calls extract_column_by_index
template <typename T = std::string>
auto get_column_by_name(const Parser::ParseResult &data,
                        const std::string &column_name) -> std::vector<T> {
  auto it = std::ranges::find(data.headers, column_name);
  if (it == data.headers.end()) {
    return {}; // Column not found
  }

  size_t column_index = std::distance(data.headers.begin(), it);
  return get_column_by_index<T>(data, column_index);
}

// Lazy view of one column. Each element converts on access and throws as
// get_column_by_index does.
template <typename T = std::string>
auto get_column_view_by_index(const Parser::ParseResult &data,
                              size_t column_index) {
  return std::views::iota(size_t{0}, data.rows.size()) |
         std::views::transform([&data, column_index](const size_t row_index) {
           const auto &row = data.rows[row_index];
           if (column_index >= row.size()) {
             throw_athelas_error("Parser: data row " +
                                 std::to_string(row_index) + " has no column " +
                                 std::to_string(column_index) + ".");
           }
           return convert_field<T>(row[column_index], row_index, column_index);
         });
}

// Extract multiple columns at once into a tuple of vectors
// Takes a ParseResult, std::array<size_t, N>{0, 1, ...N} (etc)
template <typename... Types>
auto get_columns_by_indices(const Parser::ParseResult &data,
                            std::array<size_t, sizeof...(Types)> indices) {
  return [&data, &indices]<size_t... I>(std::index_sequence<I...>) {
    return std::make_tuple(get_column_by_index<Types>(data, indices[I])...);
  }(std::make_index_sequence<sizeof...(Types)>{});
}

// Extract multiple columns at once into a tuple of vectors
// Instead of taking a std::array, as above, this takes variadic args
// Just pass in column indices!
template <typename... Types>
auto get_columns_by_indices(const Parser::ParseResult &data, size_t first_index,
                            auto... other_indices)
  requires(sizeof...(Types) == sizeof...(other_indices) + 1)
{
  std::array<size_t, sizeof...(Types)> indices{
      first_index, static_cast<size_t>(other_indices)...};
  return get_columns_by_indices<Types...>(data, indices);
}

} // namespace athelas::io
