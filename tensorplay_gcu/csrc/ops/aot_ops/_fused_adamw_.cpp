// Fused optimizer step: all parameter updates run in one device pass.

#include <cmath>
#include <optional>
#include <tuple>
#include <vector>

#include "gcu/gcu_caching_allocator.h"
#include "gcu/gcu_functions.h"
#include "ops/aot_ops/gcu_ops.h"
#include "tensorplay/ops/KernelSignatures.h"

#if !defined(TP_GCU_SIMULATION)
#include "ops/aot_ops/gcu_vendor_common.h"
#endif

namespace tensorplay {
namespace gcu {

namespace {

#if !defined(TP_GCU_SIMULATION)
using namespace vendor;

struct TensorListView {
    std::vector<TensorView> storage;
    std::vector<topsatenTensor> views;

    explicit TensorListView(const std::vector<Tensor>& list) {
        storage.reserve(list.size());
        views.reserve(list.size());
        for (const auto& t : list) {
            storage.emplace_back(t);
            views.push_back(storage.back().tensor);
        }
    }
};

bool all_contiguous_supported(const std::vector<Tensor>& list) {
    for (const auto& t : list) {
        if (!t.defined() || !supported(t) || !t.is_contiguous()) return false;
    }
    return true;
}
#endif

void fused_adamw_host(
    std::vector<Tensor>& self, std::vector<Tensor>& grads,
    std::vector<Tensor>& exp_avgs, std::vector<Tensor>& exp_avg_sqs,
    std::vector<Tensor>& max_exp_avg_sqs, const std::vector<Tensor>& state_steps,
    double lr, double beta1, double beta2, double weight_decay, double eps,
    bool amsgrad, bool maximize, const std::optional<Tensor>& grad_scale,
    const std::optional<Tensor>& found_inf) {
    if (found_inf.has_value() && found_inf->defined() &&
        values_of(*found_inf).at(0) != 0.0) {
        note_device_launch();
        return;
    }
    const double scale =
        (grad_scale.has_value() && grad_scale->defined()) ? values_of(*grad_scale).at(0) : 1.0;
    const bool has_scale = scale != 1.0 && scale != 0.0;
    const size_t count = self.size();
    for (size_t p = 0; p < count; ++p) {
        auto params = values_of(self[p]);
        auto gradients = values_of(grads[p]);
        auto mean = values_of(exp_avgs[p]);
        auto variance = values_of(exp_avg_sqs[p]);
        const double step = values_of(state_steps[p]).at(0);
        const double bias_correction1 = 1.0 - std::pow(beta1, step);
        const double bias_correction2 = 1.0 - std::pow(beta2, step);
        const double step_size = lr / bias_correction1;
        const double correction = std::sqrt(bias_correction2);
        std::vector<double> maximum;
        if (amsgrad && p < max_exp_avg_sqs.size()) maximum = values_of(max_exp_avg_sqs[p]);
        else maximum = variance;

        for (size_t i = 0; i < params.size(); ++i) {
            double gradient = has_scale ? (gradients[i] / scale) : gradients[i];
            if (maximize) gradient = -gradient;
            double param_val = params[i];
            if (weight_decay != 0.0) param_val *= (1.0 - lr * weight_decay);
            mean[i] = beta1 * mean[i] + (1.0 - beta1) * gradient;
            variance[i] = beta2 * variance[i] + (1.0 - beta2) * gradient * gradient;
            if (p < max_exp_avg_sqs.size()) maximum[i] = std::max(maximum[i], variance[i]);
            params[i] = param_val - step_size * mean[i] / (std::sqrt(maximum[i]) / correction + eps);
        }

        Tensor param_host = host_tensor(self[p].sizes().vec(), self[p].dtype());
        store_values(param_host, params);
        publish(self[p], param_host);
        Tensor mean_host = host_tensor(exp_avgs[p].sizes().vec(), exp_avgs[p].dtype());
        store_values(mean_host, mean);
        publish(exp_avgs[p], mean_host);
        Tensor variance_host = host_tensor(exp_avg_sqs[p].sizes().vec(), exp_avg_sqs[p].dtype());
        store_values(variance_host, variance);
        publish(exp_avg_sqs[p], variance_host);
        if (p < max_exp_avg_sqs.size() && amsgrad) {
            Tensor max_host = host_tensor(max_exp_avg_sqs[p].sizes().vec(),
                                          max_exp_avg_sqs[p].dtype());
            store_values(max_host, maximum);
            publish(max_exp_avg_sqs[p], max_host);
        }
    }
    note_device_launch();
}

} // namespace

void fused_adamw_kernel(
    std::vector<Tensor> self, std::vector<Tensor> grads,
    std::vector<Tensor> exp_avgs, std::vector<Tensor> exp_avg_sqs,
    std::vector<Tensor> max_exp_avg_sqs, const std::vector<Tensor>& state_steps,
    double lr, double beta1, double beta2, double weight_decay, double eps,
    bool amsgrad, bool maximize, const std::optional<Tensor>& grad_scale,
    const std::optional<Tensor>& found_inf, bool exact) {
    (void)exact;
#if !defined(TP_GCU_SIMULATION)
    if (direct_launches_enabled() && !self.empty() &&
        all_contiguous_supported(self) && all_contiguous_supported(grads) &&
        all_contiguous_supported(exp_avgs) && all_contiguous_supported(exp_avg_sqs) &&
        (!amsgrad || all_contiguous_supported(max_exp_avg_sqs)) &&
        all_contiguous_supported(state_steps)) {
        if (found_inf.has_value() && found_inf->defined() &&
            values_of(*found_inf).at(0) != 0.0) {
            note_device_launch();
            return;
        }
        if (is_gcu300()) {
            if (!amsgrad && !maximize) {
                const int step_val = static_cast<int>(std::llround(values_of(state_steps[0]).at(0)));
                bool same_step = true;
                for (size_t i = 1; i < state_steps.size(); ++i) {
                    if (static_cast<int>(std::llround(values_of(state_steps[i]).at(0))) != step_val) {
                        same_step = false;
                        break;
                    }
                }
                if (same_step) {
                    const double gs = (grad_scale.has_value() && grad_scale->defined())
                        ? values_of(*grad_scale).at(0) : 1.0;
                    const float inv_scale = (gs != 0.0) ? static_cast<float>(1.0 / gs) : 1.0f;
                    const int dev_idx = self[0].device().is_privateuse1()
                        ? static_cast<int>(self[0].device().index()) : current_device();
                    Storage noop_storage(sizeof(int32_t), &CachingAllocator::instance(), placed(dev_idx));
                    Tensor noop_t(std::move(noop_storage), {1}, ScalarType::Int32);
                    TensorView noop_v(noop_t);
                    if (!ok(topsatenFill_(noop_v, scalar_of(0.0, ScalarType::Int32), vendor::stream()))) {
                        publish(noop_t, host_result(noop_t, {1}, {0.0}, ScalarType::Int32));
                    }
                    TensorListView g_v(grads), p_v(self), m_v(exp_avgs), v_v(exp_avg_sqs);
                    std::vector<std::vector<topsatenTensor>> lists{
                        g_v.views, p_v.views, m_v.views, v_v.views};
                    if (ok(topste::topsteAdamCapturable(
                            65536, noop_v.tensor, lists,
                            static_cast<float>(lr), static_cast<float>(beta1),
                            static_cast<float>(beta2), static_cast<float>(eps),
                            step_val, /*mode=AdamW*/ 1, /*bias_correction=*/ 1,
                            static_cast<float>(weight_decay), inv_scale, vendor::stream()))) {
                        note_device_launch();
                        return;
                    }
                }
            }
        } else {
            TensorListView p_v(self), g_v(grads), m_v(exp_avgs), v_v(exp_avg_sqs),
                mv_v(max_exp_avg_sqs), st_v(state_steps);
            TensorView gs_v(grad_scale), fi_v(found_inf);
            auto outs = std::forward_as_tuple(
                p_v.views, g_v.views, m_v.views, v_v.views, mv_v.views);
            if (ok(topsatenFusedAdamw(outs, p_v.views, g_v.views, m_v.views, v_v.views,
                                      mv_v.views, st_v.views, lr, beta1, beta2,
                                      weight_decay, eps, amsgrad, maximize, gs_v, fi_v, vendor::stream()))) {
                note_device_launch();
                return;
            }
        }
    }
#endif
    fused_adamw_host(self, grads, exp_avgs, exp_avg_sqs, max_exp_avg_sqs,
                     state_steps, lr, beta1, beta2, weight_decay, eps,
                     amsgrad, maximize, grad_scale, found_inf);
}

void fused_adamw_tensor_lr_kernel(
    std::vector<Tensor> self, std::vector<Tensor> grads,
    std::vector<Tensor> exp_avgs, std::vector<Tensor> exp_avg_sqs,
    std::vector<Tensor> max_exp_avg_sqs, const std::vector<Tensor>& state_steps,
    const Tensor& lr, double beta1, double beta2, double weight_decay, double eps,
    bool amsgrad, bool maximize, const std::optional<Tensor>& grad_scale,
    const std::optional<Tensor>& found_inf, bool exact) {
    (void)exact;
#if !defined(TP_GCU_SIMULATION)
    if (!is_gcu300() && direct_launches_enabled() && !self.empty() &&
        lr.device().is_privateuse1() &&
        supported(lr) && all_contiguous_supported(self) &&
        all_contiguous_supported(grads) && all_contiguous_supported(exp_avgs) &&
        all_contiguous_supported(exp_avg_sqs) &&
        (!amsgrad || all_contiguous_supported(max_exp_avg_sqs)) &&
        all_contiguous_supported(state_steps)) {
        TensorListView p_v(self), g_v(grads), m_v(exp_avgs), v_v(exp_avg_sqs),
            mv_v(max_exp_avg_sqs), st_v(state_steps);
        TensorView lr_v(lr), gs_v(grad_scale), fi_v(found_inf);
        auto outs = std::forward_as_tuple(
            p_v.views, g_v.views, m_v.views, v_v.views, mv_v.views);
        if (ok(topsatenFusedAdamw(outs, p_v.views, g_v.views, m_v.views, v_v.views,
                                  mv_v.views, st_v.views, lr_v, beta1, beta2,
                                  weight_decay, eps, amsgrad, maximize, gs_v, fi_v, vendor::stream()))) {
            note_device_launch();
            return;
        }
    }
#endif
    const double lr_val = lr.device().is_privateuse1() ? values_of(lr).at(0) : lr.item().toDouble();
    fused_adamw_kernel(std::move(self), std::move(grads), std::move(exp_avgs),
                       std::move(exp_avg_sqs), std::move(max_exp_avg_sqs),
                       state_steps, lr_val, beta1, beta2, weight_decay, eps,
                       amsgrad, maximize, grad_scale, found_inf, exact);
}

namespace sig = tensorplay::kernel_signatures;

TENSORPLAY_LIBRARY_IMPL(PrivateUse1, GcuOptimizerKernels) {
    m.impl("_fused_adamw_", static_cast<sig::_fused_adamw_*>(&fused_adamw_kernel));
    m.impl("_fused_adamw_.tensor_lr",
           static_cast<sig::_fused_adamw___tensor_lr*>(&fused_adamw_tensor_lr_kernel));
}

} // namespace gcu
} // namespace tensorplay
