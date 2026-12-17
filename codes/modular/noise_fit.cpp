// Small bounded multinomial fits for odd, paired mixtures. All kernels use
// the same solver, starts and limits. Exact CDFs are used for final scoring.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>

namespace {
constexpr int size = 11;
using Vec = std::array<double, size>;
using Mat = std::array<Vec, size>;
struct Edge { double tail, pdf; };

// Cubic Hermite interpolation on the positive half of a symmetric tail.
// Keeping small survival probabilities avoids differences of two near-ones.
struct Table {
    const double *q, *density;
    int last;
    double step;

    Edge edge(double z) const {
        double u = std::abs(z) / step;
        if (u >= last) return {0, 0};
        int i = int(u);
        double t = u - i;
        double a = q[i], b = -step * density[i], d1 = -step * density[i+1];
        double d = 2*(a - q[i+1]) + b + d1, c = q[i+1] - a - b - d;
        return {a + t*(b + t*(c + t*d)), density[i] - t*(2*c + 3*t*d)/step};
    }
};

struct Trace {
    double left;
    const double *counts;
    int bins;
    double max_shift;
    Table table;

    // Score vector and outer-product approximation to the information matrix.
    double evaluate(const Vec &p, int n, Vec *grad=nullptr, Mat *info=nullptr) const {
        double loss = 0, central = 1, inv = 1 / p[1];
        for (int j=2; j<n; j+=3) central -= p[j+1] + p[j+2];
        for (int i=0; i<bins; ++i) {
            double count = counts[i];
            if (!count) continue;
            double x = left + i - p[0], prob = 0, core = 0;
            Vec jac{};
            for (int j=-1; j<n; j+=3) {
                for (int sign=(j<0 ? 1 : -1); sign<=1; sign+=2) {
                    int w = j + (sign<0 ? 1 : 2);
                    double weight = j<0 ? central : p[w];
                    double delta = j<0 ? x : x - sign*p[j];
                    double l = (delta-.5)*inv, r = (delta+.5)*inv;
                    Edge low = table.edge(l), high = table.edge(r);
                    double mass = l>=0 ? low.tail-high.tail :
                                  r<=0 ? high.tail-low.tail : 1-low.tail-high.tail;
                    prob += weight * mass;
                    if (grad) {
                        double dc = weight * inv * (low.pdf-high.pdf);
                        jac[0] += dc;
                        jac[1] += weight * inv * (l*low.pdf-r*high.pdf);
                        if (j<0) core = mass;
                        else {
                            jac[w] = mass - core;
                            jac[j] += sign * dc;
                        }
                    }
                }
            }
            prob = std::max(prob, 1.e-300);
            loss -= count * std::log(prob);
            if (grad) {
                for (int a=0; a<n; ++a) {
                    jac[a] = std::clamp(jac[a]/prob, -1.e12, 1.e12);
                    (*grad)[a] += count * jac[a];
                    for (int b=0; b<=a; ++b) (*info)[a][b] += count * jac[a]*jac[b];
                }
            }
        }
        return loss;
    }

    // Minimize the damped quadratic under box constraints by coordinate sweeps.
    // The total side mass is also bounded to leave at least 10% at the center.
    Vec step(const Vec &p, int n, const Vec &g, const Mat &h, double lambda) const {
        Vec move{};
        double room = .90;
        for (int j=2; j<n; j+=3) room -= p[j+1]+p[j+2];
        for (int sweep=0; sweep<10; ++sweep) {
            double change = 0;
            for (int j=0; j<n; ++j) {
                bool weight = j>1 && j%3!=2;
                double lo = j==0 ? -5 : j==1 ? .75 : weight ? 0 : 8;
                double hi = j==0 ? 5 : j==1 ? 80 : weight ? .33 : max_shift;
                double rhs = g[j];
                for (int b=0; b<n; ++b)
                    if (b!=j) rhs -= h[std::max(j,b)][std::min(j,b)] * move[b];
                double v = rhs / (h[j][j]*(1+lambda) + lambda*(weight ? 100. : .01));
                v = std::clamp(v, lo-p[j], hi-p[j]);
                if (weight) {
                    v = std::min(v, move[j]+std::max(0.,room));
                    room += move[j]-v;
                }
                change = std::max(change,std::abs(move[j]-v));
                move[j]=v;
            }
            if (change<1.e-8) break;
        }
        return move;
    }

    double optimize(Vec &p, int n, int &status) const {
        double damping=.01;
        for (int iter=0; iter<240; ++iter) {
            Vec g{};
            Mat h{};
            double before = evaluate(p,n,&g,&h);
            for (;;) {
                Vec move = step(p,n,g,h,damping), next = p;
                for (int i=0; i<n; ++i) next[i] += move[i];
                double after = evaluate(next,n);
                if (after <= before) {
                    p = next;
                    if (before-after < 1.e-6) {
                        status = iter+1;
                        return after;
                    }
                    damping = std::max(1.e-6, damping*.4);
                    break;
                }
                damping *= 5;
                if (damping>1.e9) {
                    status = -2;
                    return before;
                }
            }
        }
        status = -1;
        return evaluate(p,n);
    }

    // Seed an extra pair at a strong, unoccupied distance in the training histogram.
    double extra(const Vec &base, int previous) const {
        double best=0, shift=8;
        for (int i=0; i<bins; ++i) {
            double r = std::abs(left+i-base[0]);
            if (r<7.5 || r>max_shift+2 || counts[i]==0) continue;
            bool separate=true;
            for (int j=2; j<previous; j+=3)
                if (std::abs(r-base[j])<4) separate=false;
            if (!separate) continue;
            double strength=0;
            for (int a=std::max(0,i-2); a<=std::min(i+2,bins-1); ++a) strength+=counts[a];
            if (strength>best) { best=strength; shift=std::clamp(r,8.,max_shift); }
        }
        return shift;
    }

    // A superior large model may only be using a subset of its pairs.
    // Retry every deletion before crediting a BIC gain to increased order.
    void prune(double *lower, const double *upper, int n, int &status) const {
        Vec small{}, large{};
        std::copy_n(lower, n, small.begin());
        std::copy_n(upper, n+3, large.begin());
        double loss = evaluate(small,n);
        double total=0;
        for (int i=0; i<bins; ++i) total+=counts[i];
        if (loss - evaluate(large,n+3) <= 1.5*std::log(total)) return;
        for (int removed=2; removed<n+3; removed+=3) {
            Vec trial=large;
            std::copy(large.begin()+removed+3,large.begin()+n+3,trial.begin()+removed);
            int result;
            double candidate=optimize(trial,n,result);
            if (candidate<loss) {
                loss=candidate;
                status=result;
                small=trial;
            }
        }
        if (n==8 && small[2]>small[5]) std::swap_ranges(small.begin()+2,small.begin()+5,small.begin()+5);
        std::copy_n(small.begin(),n,lower);
    }

    void embed(const double *lower, double *upper, int n, int &status) const {
        Vec small{}, large{};
        std::copy_n(lower,n,small.begin());
        std::copy_n(upper,n+3,large.begin());
        if (evaluate(small,n)<evaluate(large,n+3)) {
            std::copy_n(lower,n,upper);
            upper[n]=max_shift;
            upper[n+1]=upper[n+2]=0;
            status=0;
        }
    }

    void fit(double *out, int n, const double *previous, int &status) const {
        Vec best{};
        if (n==2) {
            double total=0, sum=0, squares=0;
            for (int i=0; i<bins; ++i) {
                double x = left+i;
                total += counts[i];
                sum += counts[i]*x;
                squares += counts[i]*x*x;
            }
            best[0]=std::clamp(sum/total,-5.,5.);
            best[1]=std::sqrt(std::clamp(squares/total-std::pow(sum/total,2)-1./12.,.75*.75,6400.));
            optimize(best,n,status);
        } else {
            // Exact embedded smaller model protects against regressions from local minima.
            std::copy_n(previous,n-3,best.begin());
            const double peak = extra(best,n-3);
            best[n-3]=peak;
            double best_loss = evaluate(best,n);
            status = 0;
            const double spacing = max_shift>50 ? 15.5 : 14.;
            for (int start=0; start<(n>=8 ? 4 : 3); ++start) {
                Vec trial{};
                if (start==0) {
                    std::copy_n(previous,n-3,trial.begin());
                    trial[n-3]=peak;
                    for (int j=2; j<n-3; j+=3) {
                        trial[j+1]*=.95;
                        trial[j+2]*=.95;
                    }
                    trial[n-2]=trial[n-1]=.02;
                } else {
                    trial[1]=max_shift>50 ? 3. : 4.5;
                    for (int j=2; j<n; j+=3) {
                        double delta=start==1 ? spacing : (n==5 || start==3 ? 2*spacing : max_shift/((n-2)/3.));
                        trial[j]=std::min(max_shift, delta*((j+1)/3));
                        trial[j+1]=trial[j+2]=.12/((j+1)/3);
                    }
                }
                int result;
                double loss=optimize(trial,n,result);
                if (loss<best_loss) {
                    best_loss=loss;
                    best=trial;
                    status=result;
                }
            }
            for (int j=2; j<n; j+=3)
                for (int a=j+3; a<n; a+=3)
                    if (best[a]<best[j]) std::swap_ranges(best.begin()+j,best.begin()+j+3,best.begin()+a);
        }
        std::copy_n(best.begin(),n,out);
    }
};
}

extern "C" void noise_fit(int pixels, int n, const double *left, const int64_t *offsets,
                          const double *counts, double max_shift, const double *q,
                          const double *density, int last, double step, const double *previous,
                          double *params, int *status) {
    for (int i=0; i<pixels; ++i) {
        Trace trace{left[i],counts+offsets[i],int(offsets[i+1]-offsets[i]),max_shift,{q,density,last,step}};
        trace.fit(params+n*i,n,n==2 ? nullptr : previous+(n-3)*i,status[i]);
    }
}

extern "C" void noise_prune(int pixels, const double *left, const int64_t *offsets,
                           const double *counts, double max_shift, const double *q,
                           const double *density, int last, double step, double *p3, double *p5,
                           double *p7, int *s3, int *s5, int *s7) {
    for (int i=0; i<pixels; ++i) {
        Trace trace{left[i],counts+offsets[i],int(offsets[i+1]-offsets[i]),max_shift,{q,density,last,step}};
        trace.prune(p5+8*i,p7+11*i,8,s5[i]);
        trace.prune(p3+5*i,p5+8*i,5,s3[i]);
        trace.embed(p3+5*i,p5+8*i,5,s5[i]);
        trace.embed(p5+8*i,p7+11*i,8,s7[i]);
    }
}
