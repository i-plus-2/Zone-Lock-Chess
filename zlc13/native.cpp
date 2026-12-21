// Bounded integer negamax on a bipartite graph, at most 64 vertices per side.
// Scores count future blocks, so isolated vertices need no slots. The table
// checks both live masks, the mover and the graph epoch on every lookup.
#include <algorithm>
#include <cstdint>
#include <vector>

using Bits = uint64_t;
static inline int count(Bits a) { return __builtin_popcountll(a); }
static inline int indexof(Bits a) { return __builtin_ctzll(a); }
static inline Bits bit(int i) { return Bits{1} << i; }
struct Entry {
    Bits own, opp;
    uint32_t epoch;
    int8_t lo, hi, reply, turn;
};

struct Game {
    Bits edges[2][64];
    std::vector<Entry> table;
    uint32_t epoch = 0;
    int64_t nodes, cap;
    struct Limit {};

    void init(const Bits* rows, int n, int power, int64_t limit) {
        std::fill(edges[1], edges[1]+64, 0);
        for (int i=0;i<n;i++) {
            edges[0][i] = rows[i];
            for (Bits b=rows[i]; b; b &= b-1)
                edges[1][indexof(b)] |= bit(i);
        }
        if (!++epoch) { table.clear(); ++epoch; }
        table.resize(bit(power));
        nodes = 0;
        cap = limit;
    }
    Bits adj(int turn, Bits a) const {
        Bits result = 0;
        for (; a; a &= a-1) result |= edges[turn][indexof(a)];
        return result;
    }
    int run(int turn, Bits a, Bits b, int alpha, int beta, int* witness=nullptr) {
        if (!a) return 0;
        if (++nodes > cap) throw Limit{};
        if (!witness && count(b)<=alpha) return count(b);
        if (!witness && 2-count(a)>=beta) return 2-count(a);
        if (count(a)+count(b)<12) return expand(turn,a,b,alpha,beta,witness,0);
        // Two independent components with a universal vertex on both sides
        // and equal total sizes cancel. Reply in the other to secure the
        // same net score regardless of which player entered the pair first.
        Bits spareA[11]={}, spareB[11]={};
        int offset=0, fallback=-1;
        for (Bits todo=a; todo;) {
            int i=indexof(todo);
            todo &= todo-1;
            Bits hits=edges[turn][i]&b;
            Bits mates=adj(1-turn,hits)&a;
            if ((adj(turn,mates)&b)!=hits) continue;
            todo &= ~mates;
            Bits hubs=hits;
            while (hubs && (edges[1-turn][indexof(hubs)]&a)!=mates) hubs &= hubs-1;
            if (!hubs) continue;
            int size=count(mates)+count(hits);  // at most 5 + 5
            if (spareA[size]) {
                offset += count(hits)-count(spareA[size]);
                a &= ~(mates|spareA[size]);
                b &= ~(hits|spareB[size]);
                spareA[size]=0;
                fallback=i;
            } else {
                spareA[size]=mates;
                spareB[size]=hits;
            }
        }
        if (!a) {
            if (witness) *witness=fallback;
            return offset;
        }
        // Among remaining one-move components only the largest stake is
        // needed here. At the outer root we still test all maximal moves.
        Bits skip=0, largest=0;
        for (int j=2;j<=10;j++) if (spareA[j]) {
            skip |= largest;
            largest=spareA[j];
        }
        return offset+expand(turn,a,b,alpha-offset,beta-offset,witness,skip);
    }
    int expand(int turn, Bits a, Bits b, int alpha, int beta, int* witness, Bits skip) {
        // Private cells can put the WDL threshold below every feasible score,
        // even below the initial -65 sentinel. Any active move blocks at least
        // one point and leaves at most count(a)-1 opposing targets.
        if (witness && 2-count(a)>=beta) {
            *witness=indexof(a&~skip);
            return 2-count(a);
        }
        // A collision only evicts an entry. It can never prove a bound.
        Bits h = (a*0x9e3779b97f4a7c15ULL) ^ (b*0x94d049bb133111ebULL);
        Entry& e = table[(h ^ (h>>33) ^ turn) & (table.size()-1)];
        int pv=-1,lo=-65,hi=65;
        if (e.epoch==epoch && e.turn==turn && e.own==a && e.opp==b) {
            if (e.lo==e.hi || e.lo>=beta) return e.lo;
            if (e.hi<=alpha) return e.hi;
            lo=e.lo; hi=e.hi; pv=e.reply;
            alpha=std::max(alpha,lo);
            beta=std::min(beta,hi);
        }
        const int initial=alpha;
        int best=-65, move=-1;
        // Intersections of distinct crosses have size at most two.
        Bits moves[6]={}, ones=0, many=0, small=0;
        int hot=0;
        for (Bits x=a;x;x&=x-1) {
            int i=indexof(x);
            Bits hits=edges[turn][i]&b;
            int d=count(hits);
            moves[d] |= bit(i);
            hot=std::max(hot,d);
            if (d>=2) many |= hits;
            if (d<=2) small |= bit(i);
        }
        if (hot==1 && !witness) {
            // Disjoint stars. Taking an opposing hub with most leaves is best.
            int buckets[6]={};
            for (Bits x=b;x;x&=x-1) ++buckets[count(edges[1-turn][indexof(x)]&a)];
            int score=0, us=1;
            for (int d=5;d;--d) {
                score += (buckets[d]/2)*(1-d);
                if (buckets[d]&1) {score += us?1:-d; us^=1;}
            }
            return score;
        }
        if (pv>=0) {
            const int d=count(edges[turn][pv]&b);
            moves[d] ^= bit(pv);
            moves[0] = bit(pv);
        }
        for (int j=hot+1;j && best<beta;--j) {
            const int d = j==hot+1 ? 0 : j;
            for (Bits options=moves[d]&~skip;options && best<beta;options &= options-1) {
                int i=indexof(options);
                Bits hits=edges[turn][i]&b;
                if (d==1) {
                    if (hits & (many|ones)) continue;
                    ones |= hits;
                }
                if (d==2) {
                    Bits peers=a & edges[1-turn][indexof(hits)] & edges[1-turn][indexof(hits&(hits-1))];
                    if (peers & ~small || indexof(peers)!=i) continue;
                }
                Bits next=b^hits;
                // All other vertices with no remaining targets are now private.
                Bits remain=a&adj(1-turn,next);
                int k=count(hits);
                int v=k-run(1-turn,next,remain,k-beta,k-alpha);
                if (v>best) {
                    best=v;
                    move=i;
                    alpha=std::max(alpha,v);
                }
            }
        }
        if (best<=initial) hi=best;
        else if (best>=beta) lo=best;
        else lo=hi=best;
        e={a,b,epoch,int8_t(lo),int8_t(hi),int8_t(move),int8_t(turn)};
        if (witness) *witness=move;
        return best;
    }
};

// -999 means no proof within the node budget. Return no partial score.
// Request the set of maximizing moves only for a full-window root.
static int search(const Bits* rows, int n, int power, int64_t cap, int alpha,
                  int beta, int64_t* nodes, Bits* optimal, bool one) {
    static thread_local Game game;
    if (n<1 || n>64 || power<1 || power>25 || alpha>=beta) return -998;
    for (int i=0; i<n; ++i)
        if (!rows[i] || count(rows[i])>5) return -998;
    try {
        game.init(rows,n,power,cap);
        Bits a=~Bits{0}>>(64-n), b=game.adj(0,a);
        for (Bits x=b; x; x&=x-1)
            if (count(game.edges[1][indexof(x)])>5) return -998;
        int move=-1;
        int score=game.run(0,a,b,alpha,beta,one ? &move : nullptr);
        if (one) {
            if (!optimal || move<0) return -998;
            *optimal=bit(move);
        } else if (optimal) {
            *optimal=0;
            for (int i=0;i<n;i++) {
                bool dominated=false;
                for (int j=0;j<n;j++)
                    if (rows[i]!=rows[j] && (rows[i]&rows[j])==rows[i]) {
                        dominated=true;
                        break;
                    }
                if (dominated) continue;
                Bits next=b^rows[i];
                int bound=count(rows[i])-score;
                if (game.run(1,next,game.adj(1,next),bound,bound+1)<=bound)
                    *optimal |= bit(i);
            }
        }
        *nodes=game.nodes;
        return score;
    } catch (Game::Limit&) {
        *nodes=game.nodes;
        return -999;
    } catch (std::bad_alloc&) {
        return -997;
    }
}

extern "C" int evaluate(const Bits* rows, int n, int power, int64_t cap, int alpha,
                        int beta, int64_t* nodes, Bits* optimal) {
    return search(rows,n,power,cap,alpha,beta,nodes,optimal,false);
}

// Window (draw-1, draw+1). A fail-high move proves a win, an interior
// value proves a draw, and on fail-low every legal move loses.
extern "C" int prove(const Bits* rows, int n, int power, int64_t cap, int alpha,
                     int beta, int64_t* nodes, Bits* witness) {
    return search(rows,n,power,cap,alpha,beta,nodes,witness,true);
}

// Same promotion order as NumPy's float32 prior, int32 visits and float64
// quotient. Let Python resolve exact ties with its original seeded generator.
extern "C" int puct(const int32_t* visits, const float* q, const float* prior,
                    const uint8_t* legal, int total, float explore) {
    constexpr int size=13*13;
    double sum=0;
    if (total)
        for (int i=0;i<size;i++) sum+=double(q[i])*visits[i];
    const float mean=total ? float(sum/total) : 0.f;
    double best=-1e100;
    int action=-1;
    for (int i=0;i<size;i++) {
        if (!legal[i]) continue;
        const double score=(visits[i] ? q[i] : mean) + double(explore*prior[i])/(1+visits[i]);
        if (score>best) { best=score; action=i; }
        else if (score==best) action=-1;
    }
    return action;
}
