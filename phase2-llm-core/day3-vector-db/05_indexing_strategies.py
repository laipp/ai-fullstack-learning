"""
Phase 2 - Day 3: 向量索引策略 —— HNSW / IVF / PQ 原理与选型

向量检索的核心问题：在百万/亿级向量中快速找到最相似的 K 个。
暴力搜索（遍历所有向量）太慢，需要近似最近邻（ANN）索引。

本文件内容：
  1. 为什么需要 ANN 索引？
  2. IVF（倒排文件索引）
  3. HNSW（层次可导航小世界图）
  4. PQ（乘积量化）
  5. 组合索引（IVF + PQ）
  6. 选型指南

运行方式: python 05_indexing_strategies.py
"""

# ============================================================
# 1. 为什么需要 ANN？
# ============================================================

print("=" * 60)
print("1. 暴力搜索 vs ANN")
print("=" * 60)

print("""
暴力搜索（Flat/Brute-Force）：
  - 遍历所有向量，计算距离，取 top_k
  - 时间复杂度：O(n × d)，n=向量数，d=维度
  - 100万向量 × 1536维 ≈ 500ms（太慢！）
  - 精度：100%（精确结果）

ANN（Approximate Nearest Neighbor）：
  - 用索引结构加速，牺牲少量精度换速度
  - 时间复杂度：O(log n) ~ O(√n)
  - 100万向量 ≈ 1-5ms（快 100 倍！）
  - 精度：95-99%（近似结果）

  ┌─────────────────────────────────────────────┐
  │  精度 100%                                   │
  │  ↑                                          │
  │  │  ★ HNSW (99%)                            │
  │  │                                          │
  │  │  ★ IVF_FLAT (95%)                        │
  │  │                                          │
  │  │  ★ IVF_PQ (85%)                          │
  │  │                                          │
  │  └──────────────────────────────────→ 速度   │
  │     慢                              快       │
  └─────────────────────────────────────────────┘
""")

import numpy as np
import time


def brute_force_search(query: np.ndarray, vectors: np.ndarray, top_k: int = 5):
    """暴力搜索"""
    # 计算余弦相似度
    similarities = vectors @ query / (
        np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
    )
    top_indices = np.argsort(similarities)[::-1][:top_k]
    return top_indices, similarities[top_indices]


# 性能测试
n_vectors = 10000
dim = 128  # 用小维度演示

vectors = np.random.randn(n_vectors, dim).astype(np.float32)
query = np.random.randn(dim).astype(np.float32)

start = time.time()
indices, scores = brute_force_search(query, vectors, top_k=5)
elapsed = time.time() - start

print(f"暴力搜索: {n_vectors} 向量, {dim} 维")
print(f"  耗时: {elapsed*1000:.2f}ms")
print(f"  Top 5 索引: {indices}")


# ============================================================
# 2. IVF（倒排文件索引）
# ============================================================

print("\n" + "=" * 60)
print("2. IVF —— 先分区，再搜索")
print("=" * 60)

print("""
IVF 的思想：把向量空间分成 N 个区域（Voronoi cells）。
搜索时只在最近的几个区域里找，不用遍历全部。

  构建阶段：
    1. 用 K-Means 把所有向量聚成 nlist 个簇
    2. 每个向量分配到最近的簇

  搜索阶段：
    1. 找到 query 最近的 nprobe 个簇
    2. 只在这些簇内做暴力搜索

  ┌─────────────────────────────────────┐
  │     ○ ○        ○ ○ ○               │
  │   ○ ○ ○ ○    ○ ○ ○ ○              │
  │     ○ ○        ○ ○                 │
  │              ★ query               │
  │   ○ ○ ○      ○ ○ ○ ○              │
  │  ○ ○ ○ ○      ○ ○ ○               │
  │    ○ ○          ○                  │
  └─────────────────────────────────────┘
  只搜索 query 附近的 2-3 个簇（nprobe=2-3）

参数：
  - nlist: 簇的数量（推荐 sqrt(n) 到 n/1000）
  - nprobe: 搜索时探测的簇数（越大越准越慢）
""")


class SimpleIVF:
    """简化版 IVF 索引"""
    
    def __init__(self, nlist: int = 10):
        self.nlist = nlist
        self.centroids = None
        self.inverted_lists: dict[int, list] = {}
    
    def build(self, vectors: np.ndarray):
        """构建索引（K-Means 聚类）"""
        from sklearn.cluster import KMeans
        
        kmeans = KMeans(n_clusters=self.nlist, random_state=42, n_init=10)
        labels = kmeans.fit_predict(vectors)
        self.centroids = kmeans.cluster_centers_
        
        # 构建倒排列表
        self.inverted_lists = {}
        for i, label in enumerate(labels):
            if label not in self.inverted_lists:
                self.inverted_lists[label] = []
            self.inverted_lists[label].append((i, vectors[i]))
    
    def search(self, query: np.ndarray, top_k: int = 5, nprobe: int = 2):
        """搜索"""
        # Step 1: 找最近的 nprobe 个簇
        centroid_dists = np.linalg.norm(self.centroids - query, axis=1)
        nearest_clusters = np.argsort(centroid_dists)[:nprobe]
        
        # Step 2: 在这些簇内暴力搜索
        candidates = []
        for cluster_id in nearest_clusters:
            for idx, vec in self.inverted_lists.get(int(cluster_id), []):
                sim = np.dot(vec, query) / (np.linalg.norm(vec) * np.linalg.norm(query))
                candidates.append((idx, sim))
        
        # 排序取 top_k
        candidates.sort(key=lambda x: x[1], reverse=True)
        return candidates[:top_k]


# 演示
ivf = SimpleIVF(nlist=10)
ivf.build(vectors)

start = time.time()
results = ivf.search(query, top_k=5, nprobe=2)
elapsed = time.time() - start

print(f"\nIVF 搜索: nlist=10, nprobe=2")
print(f"  耗时: {elapsed*1000:.2f}ms")
print(f"  搜索的向量数: ~{n_vectors // 10 * 2} (总 {n_vectors} 的 {2/10*100:.0f}%)")

# 对比精度
brute_indices, _ = brute_force_search(query, vectors, top_k=5)
ivf_indices = [idx for idx, _ in results]
recall = len(set(brute_indices) & set(ivf_indices)) / len(brute_indices)
print(f"  Recall@5: {recall*100:.0f}%")


# ============================================================
# 3. HNSW（层次可导航小世界图）
# ============================================================

print("\n" + "=" * 60)
print("3. HNSW —— 当前最流行的 ANN 索引")
print("=" * 60)

print("""
HNSW 的思想：构建多层图结构，从粗到细搜索。

  Layer 2 (最稀疏):  A ─── B ─── C
                     │           │
  Layer 1 (中等):    A ─ D ─ B ─ E ─ C
                     │   │   │   │   │
  Layer 0 (最密集):  A─D─F─B─G─E─H─C─I

  搜索过程：
    1. 从最高层开始，找到最近的节点
    2. 下降到下一层，从该节点继续搜索
    3. 重复直到最底层
    4. 在最底层做精确搜索

  类比：
    - Layer 2 = 高速公路（快速定位大方向）
    - Layer 1 = 省道（缩小范围）
    - Layer 0 = 小路（精确到达）

参数：
  - M: 每个节点的连接数（越大越准，越费内存）
    推荐：16-64
  - efConstruction: 构建时的搜索宽度（越大索引越好，构建越慢）
    推荐：100-500
  - ef: 查询时的搜索宽度（越大越准，越慢）
    推荐：50-200

为什么 HNSW 最流行？
  - 精度高（99%+）
  - 速度快（O(log n)）
  - 支持动态插入（不需要重建）
  - 实现简单
  
缺点：
  - 内存占用大（需要存图结构）
  - 构建时间长
""")


# ============================================================
# 4. PQ（乘积量化）
# ============================================================

print("=" * 60)
print("4. PQ —— 压缩向量，省内存")
print("=" * 60)

print("""
PQ 的思想：把高维向量压缩成短编码，大幅减少内存。

  原始向量（1536维 × 4字节 = 6KB/向量）
    ↓ PQ 压缩
  编码（64字节/向量）→ 压缩 100 倍！

  原理：
    1. 把 1536 维分成 M 个子空间（如 M=64，每个 24 维）
    2. 每个子空间用 K-Means 聚成 256 个簇
    3. 每个子向量用 1 字节（0-255）表示属于哪个簇
    4. 最终：1536 维 → 64 字节

  ┌─────────────────────────────────────────────┐
  │  原始向量: [0.1, 0.2, ..., 0.5]  (1536维)   │
  │                                             │
  │  分成 M=64 个子空间:                         │
  │  [子空间1] [子空间2] ... [子空间64]           │
  │   24维      24维          24维              │
  │                                             │
  │  每个子空间量化为 1 字节:                     │
  │  [42] [128] ... [7]                         │
  │                                             │
  │  最终编码: 64 字节（压缩 96 倍）              │
  └─────────────────────────────────────────────┘

  内存对比（100万向量，1536维）：
    原始: 100万 × 6KB = 6GB
    PQ:   100万 × 64B = 64MB  ← 省了 100 倍！

  代价：精度下降（85-90%）
  适用：内存极度有限，可以接受精度损失
""")


# ============================================================
# 5. 组合索引
# ============================================================

print("=" * 60)
print("5. 组合索引 —— IVF + PQ / IVF + HNSW")
print("=" * 60)

print("""
实际系统中，通常组合多种技术：

  IVF + Flat（IVF_FLAT）：
    - IVF 分区 + 区内暴力搜索
    - 精度高，速度中等
    - 适合：100万-1000万

  IVF + PQ（IVF_PQ）：
    - IVF 分区 + PQ 压缩
    - 省内存，速度快，精度较低
    - 适合：亿级，内存有限

  IVF + SQ8（IVF_SQ8）：
    - IVF 分区 + 标量量化（float32→int8）
    - 内存减少 75%，精度损失小
    - 适合：千万级，平衡方案

  HNSW + PQ：
    - HNSW 图结构 + PQ 压缩
    - 速度快 + 省内存
    - 适合：大规模 + 高性能要求
""")


# ============================================================
# 6. 选型指南
# ============================================================

print("=" * 60)
print("6. 索引选型决策树")
print("=" * 60)

print("""
  数据量？
  │
  ├─ < 10万 → FLAT（暴力搜索就够快）
  │
  ├─ 10万 - 100万 → HNSW
  │   参数: M=16, efConstruction=200, ef=100
  │
  ├─ 100万 - 1000万 → HNSW 或 IVF_FLAT
  │   HNSW: 内存够就用（精度最高）
  │   IVF_FLAT: 内存紧张时用
  │
  ├─ 1000万 - 1亿 → IVF_SQ8 或 IVF_PQ
  │   IVF_SQ8: 精度优先
  │   IVF_PQ: 内存优先
  │
  └─ > 1亿 → IVF_PQ + 分片
      或用专门的分布式方案（Milvus 集群）

内存估算公式：
  FLAT:     n × d × 4 bytes
  HNSW:     n × d × 4 + n × M × 2 × 8 bytes（图结构）
  IVF_SQ8:  n × d × 1 byte
  IVF_PQ:   n × M bytes（M=子空间数）

示例（100万向量，1536维）：
  FLAT:     ~6 GB
  HNSW:     ~6.5 GB
  IVF_SQ8:  ~1.5 GB
  IVF_PQ:   ~64 MB

实战建议：
  1. 先用 HNSW，大多数场景够用
  2. 内存不够再考虑量化（SQ8 → PQ）
  3. 构建索引前确保数据量足够（IVF 需要足够数据做聚类）
  4. 调参时用 Recall@K 评估精度
  5. 生产环境预留 20% 内存余量
""")


print("\n\n✅ Day 3 - Part 5 完成！")
print("下一步: 06_exercises.py —— 练习")
