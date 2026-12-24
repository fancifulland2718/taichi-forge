#include "gtest/gtest.h"
#include "taichi/common/json.h"
#include <limits>
#include <utility>

namespace liong::json {
TEST(Json, ContainerDepthIsSharedWithStreamedElements) {
  const StreamedArrayField field{"rows", [] {}, [](JsonValue &) {}};
  for (auto n : {kMaxDepth - 2, kMaxDepth - 1}) {
    auto input = std::string("{\"rows\":[") + std::string(n, '[') +
                 "0" + std::string(n, ']') + "]}";
    auto *p = input.data();
    auto *end = p + input.size();
    if (n + 2 == kMaxDepth) {
      EXPECT_NO_THROW(parse(input));
      EXPECT_NO_THROW(parse_complete(input));
      EXPECT_NO_THROW(parse(p, end, field));
      EXPECT_NO_THROW(parse_complete(p, end, field));
    } else {
      EXPECT_THROW(parse(input), JsonException);
      EXPECT_THROW(parse_complete(input), JsonException);
      EXPECT_THROW(parse(p, end, field), JsonException);
      EXPECT_THROW(parse_complete(p, end, field), JsonException);
    }
  }
  EXPECT_THROW(parse_complete(std::string("\"a\0b\"", 5)), JsonException);
  EXPECT_NO_THROW(parse_complete("{}"));
}

TEST(Json, StreamsOnlyTheSelectedTopLevelArray) {
  std::vector<std::string> elements;
  const StreamedArrayField field{
      "kernels", [&] { elements.clear(); },
      [&](const JsonValue &element) { elements.push_back(print(element)); }};
  auto read = [&](const std::string &text) {
    return parse(text.data(), text.data() + text.size(), field);
  };
  const std::string input =
      R"({"prefix":{"kernels":[4]},"kernels":[{"kernels":[1]},2],"tail":3})";
  auto expected = parse(input);
  EXPECT_EQ(print(read(input)["prefix"]), print(expected["prefix"]));
  EXPECT_EQ(elements, (std::vector<std::string>{
                          print(expected["kernels"][size_t(0)]), "2"}));
  auto result = read(R"({"kernels":[1],"kernels":[],"tail":3})");
  EXPECT_TRUE(elements.empty());
  EXPECT_TRUE(result["kernels"].arr.inner.empty());
  EXPECT_EQ(result["tail"].num_int, 3);
  EXPECT_THROW(read(R"({"kernels":{}})"), JsonException);
  EXPECT_THROW(read(R"({"kernels":[1 2]})"), JsonException);
}

TEST(Json, InitializesScalarStorageForCopyAndMove) {
  const JsonValue values[] = {
      JsonValue(),
      JsonValue(nullptr),
      JsonValue(true),
      JsonValue(-7),
      JsonValue(42u),
      JsonValue(std::numeric_limits<int64_t>::min()),
      JsonValue(1.25f),
      JsonValue(-2.5),
      JsonValue("text"),
      JsonValue(std::string("owned")),
      JsonValue(JsonObject{{"nested", JsonValue(3)}}),
      JsonValue(JsonArray{JsonValue(nullptr), JsonValue(false)})};
  for (const auto &value : values) {
    const auto encoded = print(value);
    SCOPED_TRACE(encoded);
    auto check = [&](const JsonValue &candidate) {
      EXPECT_EQ(candidate.ty, value.ty);
      EXPECT_EQ(print(candidate), encoded);
      if (candidate.ty != L_JSON_BOOLEAN) {
        EXPECT_FALSE(candidate.b);
      }
      if (candidate.ty != L_JSON_INT) {
        EXPECT_EQ(candidate.num_int, 0);
      }
      if (candidate.ty != L_JSON_FLOAT) {
        EXPECT_DOUBLE_EQ(candidate.num_float, 0.0);
      }
    };
    check(value);
    JsonValue copied(value);
    check(copied);
    JsonValue moved(std::move(copied));
    check(moved);
    JsonValue assigned(true);
    assigned = value;
    check(assigned);
    assigned = std::move(moved);
    check(assigned);
  }
}

TEST(Json, PreservesFloatingValuesDuringParsingAndRoundtrip) {
  for (bool complete : {false, true}) {
    auto read = [=](const std::string &text) {
      return complete ? parse_complete(text) : parse(text);
    };
    const auto value = read(
        R"({"alpha":-0.75,"beta":1.25,"small":3.5e-7,"large":1e100,"integer":2})");
    EXPECT_EQ(value["alpha"].ty, L_JSON_FLOAT);
    EXPECT_DOUBLE_EQ(static_cast<double>(value["alpha"]), -0.75);
    EXPECT_FLOAT_EQ(static_cast<float>(value["beta"]), 1.25f);
    EXPECT_DOUBLE_EQ(value["small"].num_float, 3.5e-7);
    EXPECT_DOUBLE_EQ(value["large"].num_float, 1e100);
    EXPECT_EQ(value["integer"].ty, L_JSON_INT);
    EXPECT_EQ(static_cast<int>(value["integer"]), 2);
    const auto restored = read(print(value));
    EXPECT_DOUBLE_EQ(restored["alpha"].num_float, -0.75);
    EXPECT_DOUBLE_EQ(restored["beta"].num_float, 1.25);
    EXPECT_DOUBLE_EQ(restored["large"].num_float, 1e100);
  }
}

TEST(Json, ValidatesNumberGrammarAndRepresentableRange) {
  for (bool complete : {false, true}) {
    auto read = [=](const std::string &text) {
      return complete ? parse_complete(text) : parse(text);
    };
    const auto value = read(
        R"([0,-0,9223372036854775807,-9223372036854775808,1E+2,-2.5E-2,1e2])");
    EXPECT_EQ(value[2].num_int, std::numeric_limits<int64_t>::max());
    EXPECT_EQ(value[3].num_int, std::numeric_limits<int64_t>::min());
    EXPECT_DOUBLE_EQ(value[4].num_float, 100.0);
    EXPECT_DOUBLE_EQ(value[5].num_float, -0.025);
    EXPECT_DOUBLE_EQ(value[6].num_float, 100.0);
    EXPECT_EQ(read("0").num_int, 0);
    EXPECT_EQ(read("-1").num_int, -1);
    EXPECT_DOUBLE_EQ(read("1E2").num_float, 100.0);
    for (const auto *number : {"+1",
                               "-",
                               "01",
                               "-01",
                               "1.",
                               "1e",
                               "1e+",
                               "1e-",
                               "1-2",
                               "1+2",
                               "1e2-3",
                               "1e++2",
                               "9223372036854775808",
                               "-9223372036854775809",
                               "18446744073709551616",
                               "1e999",
                               "-1e999",
                               "NaN",
                               "Infinity",
                               ".5"}) {
      EXPECT_THROW(read(number), JsonException) << number;
      EXPECT_THROW(read(std::string("{\"value\":") + number + "}"),
                   JsonException)
          << number;
    }
  }
}
}  // namespace liong::json
