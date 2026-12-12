// One background job at a time, with progress and cancellation, and a
// completion step that runs back on the UI thread.
#pragma once

#include "engine/Demucs.h"

#include <atomic>
#include <functional>
#include <mutex>
#include <string>
#include <thread>

namespace stm::app {

class Worker {
public:
    ~Worker() { cancel(); join(); }

    bool busy() const { return busy_.load(); }

    // `job` runs on the worker thread and returns an error ("" on success).
    // `done` runs on the UI thread from service(), with that error.
    bool start(std::string name, std::function<std::string(const Progress&)> job,
               std::function<void(const std::string&)> done) {
        if (busy_) return false;
        join();
        name_ = std::move(name);
        cancel_ = false;
        busy_ = true;
        finished_ = false;
        done_ = std::move(done);
        setProgress(0.0f, name_);
        thread_ = std::thread([this, job = std::move(job)]() {
            Progress p;
            p.cancel = &cancel_;
            p.report = [this](float f, const std::string& s) { setProgress(f, s); };
            std::string err;
            try {
                err = job(p);
            } catch (const std::exception& e) {
                err = e.what();
            } catch (...) {
                err = "unexpected failure";
            }
            if (cancel_ && err.empty()) err = "cancelled";
            {
                std::lock_guard<std::mutex> lock(mutex_);
                error_ = err;
            }
            finished_ = true;
        });
        return true;
    }

    // Call once per frame.
    void service() {
        if (!finished_) return;
        finished_ = false;
        join();
        std::string err;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            err = error_;
        }
        busy_ = false;
        auto done = std::move(done_);
        done_ = nullptr;
        if (done) done(err);
    }

    void cancel() { cancel_ = true; }

    float progress(std::string& stage) const {
        std::lock_guard<std::mutex> lock(mutex_);
        stage = stage_;
        return progress_;
    }
    const std::string& name() const { return name_; }

private:
    void setProgress(float f, const std::string& s) {
        std::lock_guard<std::mutex> lock(mutex_);
        progress_ = f;
        stage_ = s;
    }
    void join() { if (thread_.joinable()) thread_.join(); }

    std::thread thread_;
    std::atomic<bool> busy_{ false }, finished_{ false }, cancel_{ false };
    mutable std::mutex mutex_;
    float progress_ = 0.0f;
    std::string stage_, error_, name_;
    std::function<void(const std::string&)> done_;
};

} // namespace stm::app
