#include <string>

#include "gtest/gtest.h"
#include "utf8proc_wrapper.h"

using namespace lbug::utf8proc;

// ASCII is checked in words of 8 bytes, so other characters are put at each position around them.
TEST(Utf8ValidationTest, FindsCharactersAtEachPosition) {
    for (auto numBytesBefore = 0u; numBytesBefore < 20; numBytesBefore++) {
        for (auto numBytesAfter = 0u; numBytesAfter < 20; numBytesAfter++) {
            const std::string before(numBytesBefore, 'a');
            const std::string after(numBytesAfter, 'z');
            const auto ascii = before + after;
            ASSERT_EQ(Utf8Proc::analyze(ascii.data(), ascii.size()), UnicodeType::ASCII);
            for (const std::string character : {"é", "成", "😂"}) {
                const auto valid = before + character + after;
                ASSERT_EQ(Utf8Proc::analyze(valid.data(), valid.size()), UnicodeType::UNICODE);
            }
            for (const std::string bytes : {"\xFF", "\x80", "\xC0\x80", "\xED\xA0\x80"}) {
                const auto invalid = before + bytes + after;
                UnicodeInvalidReason reason{};
                size_t pos = 0;
                ASSERT_EQ(Utf8Proc::analyze(invalid.data(), invalid.size(), &reason, &pos),
                    UnicodeType::INVALID);
                ASSERT_EQ(pos, numBytesBefore);
            }
            // The last character is cut off.
            const auto cut = before + "\xE6\x88";
            ASSERT_FALSE(Utf8Proc::isValid(cut.data(), cut.size()));
        }
    }
}
