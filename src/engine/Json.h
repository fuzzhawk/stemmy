// Small JSON reader and writer: enough for the model manifest, project files
// and analysis reports.
#pragma once

#include <map>
#include <string>
#include <vector>

namespace stm {

struct JsonValue {
    enum class Type { Null, Bool, Number, String, Array, Object } type = Type::Null;
    bool boolean = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonValue> array;
    std::vector<std::pair<std::string, JsonValue>> object;

    const JsonValue& operator[](const std::string& key) const;
    bool has(const std::string& key) const;
    double numOr(const std::string& key, double fallback) const;
    std::string strOr(const std::string& key, const std::string& fallback) const;
    bool boolOr(const std::string& key, bool fallback) const;
};

bool parseJson(const std::string& text, JsonValue& out, std::string* error = nullptr);

// Streaming writer producing indented output.
class JsonWriter {
public:
    JsonWriter& beginObject();
    JsonWriter& endObject();
    JsonWriter& beginArray();
    JsonWriter& endArray();
    JsonWriter& key(const std::string& k);
    JsonWriter& value(double v);
    JsonWriter& value(int v) { return value(static_cast<double>(v)); }
    JsonWriter& value(bool v);
    JsonWriter& value(const std::string& v);
    JsonWriter& value(const char* v) { return value(std::string(v)); }
    template <class T> JsonWriter& field(const std::string& k, const T& v) { key(k); return value(v); }
    const std::string& str() const { return out_; }

private:
    void separator();
    std::string out_;
    std::vector<bool> first_;
    bool afterKey_ = false;
};

std::string jsonEscape(const std::string& s);

} // namespace stm
