// Compile against the generated header under target/glimmer-fast.
#include "glimmer-lines.h"
#include <cassert>

int main() {
    const std::string first = "     8\t    a\n     9\t\n    10\t\tb\n";
    const std::string second = "   101\tx\n   102\ty\n   103\tz\n";
    const std::string body = "    a\n\n\tb\n";
    assert(glimmer_numbered_lines("").empty());
    assert(glimmer_numbered_lines("1\ta\n2\tb\n3\tc\n").empty());
    assert(glimmer_numbered_lines("     1\ta\n     2\tb\n     4\tc\n").empty());
    assert(glimmer_numbered_lines("     1\ta\n     2\tb\n     3\tc").empty());
    assert(glimmer_numbered_lines("   12x\ta\n    13\tb\n    14\tc\n").empty());
    assert(glimmer_numbered_lines(first) == body);
    assert(glimmer_numbered_lines("prompt\n" + first + "tail\n") == body);
    assert(glimmer_numbered_lines("     1\tignore\n" + first + "    90\tignore\n") == body);
    assert(glimmer_numbered_lines(first + "end\n" + second) == body + "x\ny\nz\n");
    assert(glimmer_numbered_lines(second + first) == "x\ny\nz\n" + body);
    assert(glimmer_numbered_lines("     1\t🙂\n     2\t1\n     3\t    \n") == "🙂\n1\n    \n");
}
