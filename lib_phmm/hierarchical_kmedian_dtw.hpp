#include<vector>
#include<cmath>
#include<cstdlib>
#include<algorithm>
#include<random>
#include<utility>
#include<set>
#include<map>
#include<iostream>

using namespace std;

using Vec = vector<double>; // duplicate
using Mat = vector<Vec>;    // duplicate
using Dataset = vector<Mat>;

inline double euc(Vec &x, Vec &y) {
  int n = x.size();
  double distance = 0.0;
  for(int i = 0; i < n; i++) {
    distance += pow(x[i] - y[i], 2);
  }
  return distance;
}

// How dtw() turns the summed warp-path cost into a distance.
enum DtwNorm {
  DTW_NORM_PATH = 0,   // divide by warp-path length (per-step mean)
  DTW_NORM_NONE = 1,   // raw summed cost
  DTW_NORM_LENGTH = 2  // divide by n + m (fixed per pair, path-independent)
};

// rel_band > 0 switches to a band that follows the straight line from (0, 0)
// to (n, m) and is rel_band * max(n, m) frames wide on each side (at least
// warping_band), instead of a band around i == j widened to |n - m|. The
// widened band lets the extra loops of a longer whistle match a few frames of
// the shorter one at little cost; along the slanted band a longer sequence is
// stretched evenly onto the shorter one. length_penalty adds
// length_penalty * |log(n / m)| to the normalized distance, so a length ratio
// costs something on its own. Both 0 (the defaults) give the original DTW.
inline double dtw(Mat &x, Mat &y, int warping_band, int norm = DTW_NORM_PATH,
                  double rel_band = 0.0, double length_penalty = 0.0) {
  int n = x.size();
  int m = y.size();

  // Two rolling rows instead of full (n+1) x (m+1) matrices: the DP only
  // reads row i-1 and row i, and a full matrix for a ~38k-frame candidate
  // pair is ~17 GB.
  Vec prev(m + 1, INFINITY), cur(m + 1, INFINITY);
  vector<int> prev_len(m + 1, 0), cur_len(m + 1, 0);
  prev[0] = 0.0;
  int prev_lo = 0, prev_hi = 0;  // columns row i - 1 wrote; anything else is unreachable

  bool slanted = rel_band > 0;
  int w = max(warping_band, abs(n - m));
  if(slanted) {
    w = max(warping_band, (int)ceil(rel_band * max(n, m)));
    // the band moves by up to m / n columns per row: keep neighbouring rows connected
    w = max(w, (int)ceil((double)max(n, m) / max(1, min(n, m))));
  }

  for(int i = 1; i <= n; i++) {
    int centre = slanted ? (int)lround((double)i * m / n) : i;
    int j_start = max(1, centre - w);
    int j_end = min(m, centre + w);
    for(int j = j_start; j <= j_end; j++) {
      double up   = (j >= prev_lo && j <= prev_hi) ? prev[j] : INFINITY;
      double diag = (j - 1 >= prev_lo && j - 1 <= prev_hi) ? prev[j - 1] : INFINITY;
      double left = j > j_start ? cur[j - 1] : INFINITY;

      // same tie-break order as the old min3(up, diag, left)
      double best = up;
      int best_len = prev_len[j];
      if(diag < best) { best = diag; best_len = prev_len[j - 1]; }
      if(left < best) { best = left; best_len = cur_len[j - 1]; }

      cur[j] = best + euc(x[i - 1], y[j - 1]);
      cur_len[j] = best_len + 1;
    }
    swap(prev, cur);
    swap(prev_len, cur_len);
    prev_lo = j_start;
    prev_hi = j_end;
  }
  double total = prev_hi == m ? prev[m] : INFINITY;
  int path_len = prev_len[m];

  // DTW_NORM_PATH makes distances comparable across candidate regions of
  // different durations, but the DP minimizes the summed cost, not this
  // mean, and a longer path over cheap cells lowers the mean.
  // DTW_NORM_LENGTH divides by n + m instead, which is fixed per pair, so
  // the DP's optimum stays the optimum of the returned distance.
  double d = total / path_len;
  if(norm == DTW_NORM_NONE) d = total;
  if(norm == DTW_NORM_LENGTH) d = total / (n + m);
  return d + length_penalty * fabs(log((double)n / m));
}

inline int instance_pair_hash(int i, int j, int n_instances) {
  return i * n_instances + j;
}

class DistanceManagement {
public:
  DistanceManagement(Dataset *dataset, int warping_band, int norm = DTW_NORM_PATH,
                     double rel_band = 0.0, double length_penalty = 0.0)
    :dataset(dataset), warping_band(warping_band), norm(norm), rel_band(rel_band), length_penalty(length_penalty) {
    store = Mat(dataset->size(), Vec(dataset->size(), INFINITY));
  }

  double distance(int i, int j) {
    if(isinf(store[i][j])) {
      store[i][j] = dtw((*dataset)[i], (*dataset)[j], warping_band, norm, rel_band, length_penalty);
      store[j][i] = store[i][j];
    }
    return store[i][j];
  }

  double density(int anchor, vector<int> instances) {
    if(instances.empty()) {
      return 0.0;
    }
    double total = 0.0;
    for(int i = 0; i < instances.size(); i++) {
      total += this -> distance(instances[i], anchor);
    }
    double avg_distance = total / instances.size();
    if(avg_distance == 0) {
      return INFINITY;
    }
    return 1.0 / avg_distance;
  }
  
  int size() {
    return dataset -> size();
  }

private:
  int warping_band;
  int norm;
  double rel_band;
  double length_penalty;
  Dataset *dataset;
  Mat store;
};


inline int sample_medoid(DistanceManagement &x, vector<int> &instances, int anchor, mt19937 &gen) {
  int n = instances.size();
  Vec cum_distances = Vec(n, 0.0);
  for(int i = 0; i < n; i++) {
    cum_distances[i] = x.distance(anchor, instances[i]);
    if(i > 0) cum_distances[i] += cum_distances[i - 1];
  }
  std::uniform_real_distribution<> dis(0.0, cum_distances[n - 1]);
  double r = dis(gen);
  for(int i = 0; i < n; i++) {
    if(anchor != instances[i]) {
      if(r < cum_distances[i]) return instances[i];
    }
  }
  return instances[n - 1];
}

inline pair<int, double> select_medoid(int medoid, double current_avg, vector<int> &inst, DistanceManagement &x) {
  int new_medoid = medoid;
  double min_avg_dist = current_avg;
  int n = (int)inst.size();
  for(int i = 0; i < n; i++) {
    double total = 0.0;
    for(int j = 0; j < n; j++) {
      total += x.distance(inst[i], inst[j]);
    }
    double avg = total / n;
    if(avg < min_avg_dist) {
      min_avg_dist = avg;
      new_medoid = inst[i];
    }
  }
  return make_pair(new_medoid, min_avg_dist);
}


// A single random (anchor, sample) initialization only has roughly a
// coin-flip's chance of splitting a smooth (non-sharply-clustered) real
// distance distribution into two halves that both beat the parent's
// already-optimized single-medoid density -- on real DTW-distance data
// that made branches give up (settle for one coarse medoid) after just
// 1-2 levels almost everywhere. Trying several random restarts and
// keeping the densest split makes that per-level roll far less luck-
// dependent, without reintroducing an external distance/count threshold.
const int KMEDOIDS_RESTARTS_DEFAULT = 10;

// A child only marginally less dense than its parent (e.g. from one
// restart's random assignment noise) shouldn't permanently give up on
// that whole branch -- allow it to keep splitting as long as it's within
// this fraction of the parent's density.
const double DENSITY_TOLERANCE_DEFAULT = 0.05;

// leaves (optional): filled with medoid -> the instances of the leaf it
// stopped on, medoid included. A branch that splits further does not pass
// its own anchor/sample down to either child, so those can end up in no leaf.
inline void kmedoids(DistanceManagement &x, vector<int> &instances, set<int> &medoids, int epochs, double parent_density,
		      int restarts = KMEDOIDS_RESTARTS_DEFAULT, double tolerance = DENSITY_TOLERANCE_DEFAULT,
		      map<int, vector<int>> *leaves = nullptr) {
  int n = instances.size();
  if(n <= 2) {
    medoids.insert(instances.begin(), instances.end());
    if(leaves) {
      for(int i : instances) (*leaves)[i] = {i};
    }
    return;
  }

  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<std::mt19937::result_type> dist(0, n - 1);

  int best_anchor = -1, best_sample = -1;
  double best_anchor_density = -INFINITY, best_sample_density = -INFINITY;
  vector<int> best_anchor_inst, best_sample_inst;
  double best_score = -INFINITY;

  for(int restart = 0; restart < restarts; restart++) {
    int anchor = instances[dist(gen)];
    int sample = sample_medoid(x, instances, anchor, gen);

    vector<int> anchor_inst, sample_inst;
    auto partition = [&]() {
      anchor_inst.clear();
      sample_inst.clear();

      double total_anchor = 0.0;
      double total_sample = 0.0;
      for(int i = 0; i < n; i++) {
	if(instances[i] != anchor and instances[i] != sample) {
	  double d_anchor = x.distance(anchor, instances[i]);
	  double d_sample = x.distance(sample, instances[i]);
	  total_anchor += d_anchor;
	  total_sample += d_sample;
	  if(d_anchor < d_sample) {
	    anchor_inst.push_back(instances[i]);
	  } else {
	    sample_inst.push_back(instances[i]);
	  }
	}
      }
      return make_pair(total_anchor, total_sample);
    };

    for(int epoch = 0; epoch < epochs; epoch++) {
      auto totals = partition();

      double avg_anchor = totals.first / max(1, (int)anchor_inst.size());
      double avg_sample = totals.second / max(1, (int)sample_inst.size());
      auto new_anchor = select_medoid(anchor, avg_anchor, anchor_inst, x);
      auto new_sample = select_medoid(sample, avg_sample, sample_inst, x);

      if(anchor == new_anchor.first and sample == new_sample.first) break;

      anchor = new_anchor.first;
      sample = new_sample.first;
    }
    // If the loop above hit the epoch cap instead of converging, anchor/
    // sample were just updated to new_anchor/new_sample but anchor_inst/
    // sample_inst still reflect the previous (pre-update) anchor/sample --
    // repartition once more so the medoids and the density() computed
    // below always agree with the same anchor/sample.
    partition();

    double anchor_density = x.density(anchor, anchor_inst);
    double sample_density = x.density(sample, sample_inst);
    double score = anchor_density + sample_density;

    if(score > best_score) {
      best_score = score;
      best_anchor = anchor;
      best_sample = sample;
      best_anchor_density = anchor_density;
      best_sample_density = sample_density;
      best_anchor_inst = anchor_inst;
      best_sample_inst = sample_inst;
    }
  }

  double tolerant_parent_density = parent_density * (1.0 - tolerance);

  if(best_anchor_density > tolerant_parent_density) {
    kmedoids(x, best_anchor_inst, medoids, epochs, best_anchor_density, restarts, tolerance, leaves);
  } else {
    medoids.insert(best_anchor);
    if(leaves) {
      (*leaves)[best_anchor] = best_anchor_inst;
      (*leaves)[best_anchor].push_back(best_anchor);
    }
  }
  if(best_sample_density > tolerant_parent_density) {
    kmedoids(x, best_sample_inst, medoids, epochs, best_sample_density, restarts, tolerance, leaves);
  } else {
    medoids.insert(best_sample);
    if(leaves) {
      (*leaves)[best_sample] = best_sample_inst;
      (*leaves)[best_sample].push_back(best_sample);
    }
  }
}

