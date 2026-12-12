#include "Json.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace stm {

static const JsonValue kNull;

const JsonValue& JsonValue::operator[](const std::string& key) const {
    for (const auto& kv : object) if (kv.first == key) return kv.second;
    return kNull;
}
bool JsonValue::has(const std::string& key) const {
    for (const auto& kv : object) if (kv.first == key) return true;
    return false;
}
double JsonValue::numOr(const std::string& k, double f) const {
    const auto& v = (*this)[k];
    return v.type == Type::Number ? v.num : f;
}
std::string JsonValue::strOr(const std::string& k, const std::string& f) const {
    const auto& v = (*this)[k];
    return v.type == Type::String ? v.str : f;
}
bool JsonValue::boolOr(const std::string& k, bool f) const {
    const auto& v = (*this)[k];
    return v.type == Type::Bool ? v.boolean : f;
}

namespace {
struct Parser {
    const std::string& s;
    size_t i = 0;
    std::string err;
    void ws() { while (i < s.size() && (s[i] == ' ' || s[i] == '\n' || s[i] == '\r' || s[i] == '\t')) ++i; }
    bool fail(const char* m) { if (err.empty()) err = std::string(m) + " at offset " + std::to_string(i); return false; }
    bool parseString(std::string& out) {
        if (s[i] != '"') return fail("expected string");
        ++i;
        while (i < s.size() && s[i] != '"') {
            char c = s[i++];
            if (c != '\\') { out += c; continue; }
            if (i >= s.size()) return fail("bad escape");
            char e = s[i++];
            switch (e) {
            case 'n': out += '\n'; break;
            case 't': out += '\t'; break;
            case 'r': out += '\r'; break;
            case 'b': out += '\b'; break;
            case 'f': out += '\f'; break;
            case 'u': {
                if (i + 4 > s.size()) return fail("bad unicode escape");
                unsigned cp = static_cast<unsigned>(std::strtoul(s.substr(i, 4).c_str(), nullptr, 16));
                i += 4;
                if (cp >= 0xD800 && cp < 0xDC00 && i + 6 <= s.size() && s[i] == '\\' && s[i + 1] == 'u') {
                    unsigned lo = static_cast<unsigned>(std::strtoul(s.substr(i + 2, 4).c_str(), nullptr, 16));
                    i += 6;
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                if (cp < 0x80) out += char(cp);
                else if (cp < 0x800) { out += char(0xC0 | (cp >> 6)); out += char(0x80 | (cp & 0x3F)); }
                else if (cp < 0x10000) { out += char(0xE0 | (cp >> 12)); out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F)); }
                else { out += char(0xF0 | (cp >> 18)); out += char(0x80 | ((cp >> 12) & 0x3F)); out += char(0x80 | ((cp >> 6) & 0x3F)); out += char(0x80 | (cp & 0x3F)); }
                break;
            }
            default: out += e;
            }
        }
        if (i >= s.size()) return fail("unterminated string");
        ++i;
        return true;
    }
    bool parse(JsonValue& v) {
        ws();
        if (i >= s.size()) return fail("unexpected end");
        char c = s[i];
        if (c == '{') {
            v.type = JsonValue::Type::Object; ++i; ws();
            if (i < s.size() && s[i] == '}') { ++i; return true; }
            for (;;) {
                ws();
                std::string k;
                if (!parseString(k)) return false;
                ws();
                if (i >= s.size() || s[i] != ':') return fail("expected ':'");
                ++i;
                JsonValue child;
                if (!parse(child)) return false;
                v.object.emplace_back(std::move(k), std::move(child));
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == '}') { ++i; return true; }
                return fail("expected ',' or '}'");
            }
        }
        if (c == '[') {
            v.type = JsonValue::Type::Array; ++i; ws();
            if (i < s.size() && s[i] == ']') { ++i; return true; }
            for (;;) {
                JsonValue child;
                if (!parse(child)) return false;
                v.array.push_back(std::move(child));
                ws();
                if (i < s.size() && s[i] == ',') { ++i; continue; }
                if (i < s.size() && s[i] == ']') { ++i; return true; }
                return fail("expected ',' or ']'");
            }
        }
        if (c == '"') { v.type = JsonValue::Type::String; return parseString(v.str); }
        if (s.compare(i, 4, "true") == 0) { v.type = JsonValue::Type::Bool; v.boolean = true; i += 4; return true; }
        if (s.compare(i, 5, "false") == 0) { v.type = JsonValue::Type::Bool; i += 5; return true; }
        if (s.compare(i, 4, "null") == 0) { i += 4; return true; }
        char* end = nullptr;
        v.num = std::strtod(s.c_str() + i, &end);
        if (end == s.c_str() + i) return fail("unexpected character");
        v.type = JsonValue::Type::Number;
        i = static_cast<size_t>(end - s.c_str());
        return true;
    }
};
} // namespace

bool parseJson(const std::string& text, JsonValue& out, std::string* error) {
    Parser p{ text, 0, {} };
    out = JsonValue{};
    if (!p.parse(out)) { if (error) *error = "JSON: " + p.err; return false; }
    return true;
}

std::string jsonEscape(const std::string& s) {
    std::string o;
    for (char c : s) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (static_cast<unsigned char>(c) < 0x20) { char b[8]; std::snprintf(b, sizeof b, "\\u%04x", c); o += b; }
            else o += c;
        }
    }
    return o;
}

void JsonWriter::separator() {
    if (afterKey_) { afterKey_ = false; return; }
    if (!first_.empty()) {
        if (!first_.back()) out_ += ',';
        first_.back() = false;
        out_ += '\n';
        out_.append(first_.size() * 2, ' ');
    }
}
JsonWriter& JsonWriter::beginObject() { separator(); out_ += '{'; first_.push_back(true); return *this; }
JsonWriter& JsonWriter::beginArray() { separator(); out_ += '['; first_.push_back(true); return *this; }
JsonWriter& JsonWriter::endObject() {
    const bool empty = first_.back(); first_.pop_back();
    if (!empty) { out_ += '\n'; out_.append(first_.size() * 2, ' '); }
    out_ += '}'; return *this;
}
JsonWriter& JsonWriter::endArray() {
    const bool empty = first_.back(); first_.pop_back();
    if (!empty) { out_ += '\n'; out_.append(first_.size() * 2, ' '); }
    out_ += ']'; return *this;
}
JsonWriter& JsonWriter::key(const std::string& k) { separator(); out_ += '"' + jsonEscape(k) + "\": "; afterKey_ = true; return *this; }
JsonWriter& JsonWriter::value(double v) {
    separator();
    if (!std::isfinite(v)) { out_ += "null"; return *this; }
    char b[32];
    std::snprintf(b, sizeof b, "%.6g", v);
    out_ += b; return *this;
}
JsonWriter& JsonWriter::value(bool v) { separator(); out_ += v ? "true" : "false"; return *this; }
JsonWriter& JsonWriter::value(const std::string& v) { separator(); out_ += '"' + jsonEscape(v) + '"'; return *this; }

} // namespace stm
