# Diffusion-Based Multi-UAV Coverage Optimization With Local Observations and Topology-Aware Motion Scaling

**中文题名：基于局部观测与拓扑感知运动缩放的扩散式多无人机覆盖优化**

> 双语初稿，2026-12-01修订。英文为投稿正文基础，中文为对应译稿，不与英文同时计入页数。本次仅撰写 Introduction、System Model、Proposed Method；按完整英文 letter 约5–6页预留后续实验和结论篇幅，实际页数须由双栏模板确认。摘要按作者提供的英文原文保留。**其中数值与稳定性结论尚不能直接归属于新方法 N3-Dropped，须依据最终配对评估核验；详见独立作者备注。** 本稿未把尚未完成的消融结果当作实测结论。方法章节已嵌入所提供的图2–4，中英文按图示流程展开。原图尚含旧维度及个别符号，当前方法以正文定义为准；投稿前图稿修订清单见[作者备注](author_notes.md#72-图稿位置与修订项)。

---

# English Manuscript

## Abstract

Unmanned aerial vehicle (UAV) networks have emerged as a promising solution for providing flexible wireless coverage in dynamic environments, particularly when terrestrial communication infrastructure is unavailable or damaged. However, cooperative coverage optimization remains challenging due to limited local observations, dynamic user distributions, and the need to maintain multi-hop connectivity among UAVs. In this paper, we propose a diffusion-based multi-UAV coverage optimization framework that integrates decentralized decision-making, SINR-guided user association, and topology-aware motion control. First, we develop a fully local observation scheme with a set-based feature extraction network to capture neighboring UAV states and dynamically varying user information. Second, a diffusion-based actor learns continuous UAV mobility policies, while user association is handled separately through an SINR-guided Top-K mechanism, reducing the complexity of joint decision-making. Third, we introduce an exponential motion scaling strategy based on the shortest hop distance to a base station, which adaptively adjusts UAV movements to mitigate connectivity disruptions. The proposed framework follows the centralized training with decentralized execution paradigm, enabling each UAV to make autonomous decisions based solely on local observations during deployment. Simulation results demonstrate that the proposed method improves the coverage ratio by 16.6 percentage points and the throughput by 199.4 Mbps compared with the Gaussian-policy baseline, while also exhibiting advantages in maintaining network topology stability. These results highlight the effectiveness of diffusion-based mobility control for cooperative multi-UAV communication networks.

**Index Terms—** UAV networks, coverage optimization, local observations, diffusion policies, multi-agent reinforcement learning.

## I. Introduction

UAVs can serve as aerial access points to provide wireless coverage where ground infrastructure is unavailable, overloaded, or expensive to build. They can move as needed to support disaster response, temporary events, remote-area access, and infrastructure inspection. By acting as both access points and relays, multiple UAVs can extend service beyond the direct coverage of ground base stations (BSs). This flexibility makes UAV networks a useful addition to ground networks as users and their communication needs change over time.

However, cooperative deployment is difficult when each UAV can observe only a small part of the environment. As UAVs and users move, the visible users and neighbors change. Similar local observations may also hide different network conditions beyond the sensing range. An action that seems useful locally may therefore reduce service elsewhere. Backhaul connectivity adds another challenge. A UAV moving toward more users may break a relay link and disconnect other UAVs that rely on it. Their users then lose service even if the access links remain strong. UAVs must therefore expand coverage while keeping a path to a BS.

Previous studies have addressed several parts of this problem. Analytical models and geometric optimization have been used to improve UAV placement [1](https://doi.org/10.1109/LCOMM.2016.2578312). Learning-based trajectory control has considered mobile users and inter-cell interference [2](https://arxiv.org/abs/2204.01597), while multi-agent learning has been used to improve cooperation and connectivity in multi-hop UAV networks [3](https://arxiv.org/abs/2505.08448). These approaches provide a basis for cooperative deployment, but leave two design questions: how to represent changing local observations, and how to adjust movement to a UAV's role in the relay network. Keeping only some observed users may hide useful service opportunities, while including full adjacency vectors makes the policy input more complex. Learning both movement and user-specific association scores also adds to the learning task, even when measured link quality can guide association directly.

This letter proposes a diffusion-based framework for multi-UAV coverage optimization. It learns UAV movement, uses a separate rule for user association, and adjusts movement based on network topology. The framework follows centralized training with decentralized execution: during deployment, each UAV uses only information measured locally or received through local messages. The three main contributions are:

1. **UE feature aggregation and compact neighbor observations.** A shared network encodes all locally detected UEs. Their features are then aggregated into a representation that does not depend on user order. We combine this representation with the UAV's own state and nearby-UAV information to describe local demand and relay conditions without full adjacency vectors.
2. **Diffusion mobility control and independent SINR-guided association.** A conditional diffusion actor generates continuous movement commands. A separate SINR-guided Top-K protocol selects service connections under link-quality and capacity constraints. The policy therefore learns movement without having to output a score for every user.
3. **Topology-aware motion scaling.** An exponential function of the shortest hop count to a BS scales each UAV's movement. UAVs with fewer hops move more cautiously, while those with more hops or no BS connection retain greater mobility. This rule aims to reduce disruption near gateway access while allowing the network to expand.

## II. System Model

This section defines the UAV-assisted network, its spatial setting, and node mobility. It then describes the access and backhaul links that determine whether a UE can receive service. Based on these models, we formulate the coverage and throughput objective under movement, connectivity, and service-capacity constraints.

### A. Problem Formulation

We consider a rectangular service area \(\mathcal A=[0,W]\times[0,H]\), where \(W\) and \(H\) denote its width and length. The network consists of UAVs \(\mathcal U=\{1,\ldots,U\}\), ground UEs \(\mathcal M=\{1,\ldots,M\}\), and fixed BS gateways \(\mathcal G=\{1,\ldots,G\}\). As shown in Fig. 1, UAVs act as access points for ground users and as relays for other UAVs. A UE obtains network service only when its serving UAV can reach a BS, either directly or through other UAVs.

![Multi-hop UAV-assisted access network](figure/灾区多跳无人机通信网络示意图.png)

*Fig. 1. UAV-assisted wireless access with multi-hop forwarding to a surviving BS. Shaded access regions are illustrative; actual service requires discovery, sufficient downlink SINR, available capacity, and gateway reachability.*

The mission is divided into \(T\) slots of duration \(\Delta t\), with decisions indexed by \(t\in\{0,\ldots,T-1\}\). The horizontal positions of UAV \(i\) and UE \(m\) are \(\mathbf p_i^t\) and \(\mathbf q_m^t\), respectively. UAVs fly at a fixed altitude \(z_{\rm U}\), while UEs remain on the ground. Their three-dimensional positions are therefore \(\mathbf x_i^t=(\mathbf p_i^t,z_{\rm U})\) and \(\mathbf x_m^t=(\mathbf q_m^t,0)\). BS \(g\) has a fixed position \(\mathbf b_g\). Link distances are measured between the corresponding three-dimensional positions.

UAVs are initially spread over the service area, and UEs move independently according to a bounded random-walk model. Each UAV chooses a normalized horizontal command \(\mathbf a_i^t\) with \(\|\mathbf a_i^t\|_2<1\). Its position evolves as
\[
\mathbf p_i^{t+1}=
\mathcal R_{\mathcal A}\!\left(
\mathbf p_i^t+v_{\max}\Delta t\,\alpha(h_i^t)\mathbf a_i^t
\right), \tag{1}
\]
where \(v_{\max}\) is the maximum speed and \(\mathcal R_{\mathcal A}\) applies coordinate-wise mirror reflection at the boundary. The pre-movement gateway hop count \(h_i^t\) is defined in Section II-B; the scaling function \(\alpha\) is introduced in Section III-C. UE motion follows the same boundary rule. Initialization distributions and numerical mobility settings are specified in the evaluation.

Each UAV makes movement decisions from its own local observation \(o_i^t\), rather than the full network state. These decisions change both nearby access conditions and the backhaul topology. The task is to coordinate UAV movement so that more UEs receive service at useful data rates while the required BS paths remain available.

### B. Communication Model

The network contains UAV–UE access links, UAV–UAV relay links, and UAV–BS gateway links. Access quality determines which UEs can communicate with a UAV, while the relay and gateway links determine whether that UAV can forward traffic to a BS.

**Backhaul links and connectivity.** A UAV–UAV edge exists if \(\|\mathbf x_i^t-\mathbf x_j^t\|_2\le D_{\rm UU}\), and direct gateway access is available if \(\|\mathbf x_i^t-\mathbf b_g\|_2\le D_{\rm UG}\). The thresholds \(D_{\rm UU}\) and \(D_{\rm UG}\) model the respective backhaul ranges. The shortest number of edges from UAV \(i\) to any BS defines \(h_i^t\). Direct access corresponds to one hop; an unreachable UAV is assigned \(h_i^t=U+1\). BSs are route endpoints and do not provide hidden forwarding between UAV components. Separate components can serve UEs if each has its own BS path. Backhaul capacity is assumed sufficient, and routing summaries are updated at decision instants.

**UAV–UE access and discovery.** Let \(d_{im}^t\) and \(\vartheta_{im}^t\) denote the UAV–UE distance and elevation angle. We adopt a probabilistic line-of-sight model [6](https://doi.org/10.1109/LWC.2014.2342736). Omitting the time superscript for brevity, its average path loss and power gain are
\[
\begin{aligned}
L_{im}&=20\log_{10}\frac{4\pi f_c d_{im}}{c_0}
+p_{im}^{\rm L}\eta_{\rm L}+(1-p_{im}^{\rm L})\eta_{\rm N},\\
p_{im}^{\rm L}&=\left[1+a_{\rm L}e^{-b_{\rm L}(\vartheta_{im}-a_{\rm L})}\right]^{-1},
\qquad g_{im}=10^{-L_{im}/10}.
\end{aligned}\tag{2}
\]
Here \(f_c\) is the carrier frequency, \(c_0\) is the speed of light, and the remaining coefficients characterize propagation conditions.

Each UAV has bandwidth \(B\), total transmit power \(P\), and a service capacity of \(K\) UEs. Each served UE receives fixed shares \(B/K\) and \(P/K\). Under full-load inter-UAV reuse,
\[
\Gamma_{im}^{t}=
\frac{(P/K)g_{im}^{t}}{\sigma_{\rm DL}^{2}+
\sum_{j\ne i}(P/K)g_{jm}^{t}},
\qquad
R_{im}^{t}=\frac{B}{K}\log_2(1+\Gamma_{im}^{t}), \tag{3}
\]
where \(\sigma_{\rm DL}^{2}\) is the noise power over a service channel. All other UAVs contribute interference regardless of their actual load or gateway connectivity. Association therefore changes the served links, but not the assumed interference or resource share per link.

UEs transmit discovery beacons on resources orthogonal to the downlink. Ignoring inter-beacon interference, the received SNR is \(\Gamma_{im}^{\rm UL,t}=P_{\rm b}g_{im}^{t}/\sigma_{\rm b}^{2}\), where \(P_{\rm b}\) and \(\sigma_{\rm b}^{2}\) are beacon power and receiver noise power. Define
\[
\begin{aligned}
\mathcal D_i^t&=\{m:\Gamma_{im}^{\rm UL,t}\ge\Gamma_{\rm sense}\},\\
\mathcal F_i^t&=\{m\in\mathcal D_i^t:
\Gamma_{im}^{t}\ge\Gamma_{\rm DL},\ h_i^t\le U\}.
\end{aligned}\tag{4}
\]
The detected set \(\mathcal D_i^t\) supports observation, including at disconnected UAVs. The service-eligible set \(\mathcal F_i^t\) additionally requires sufficient downlink quality and a valid backhaul route. Discovery alone is therefore not counted as service.

### C. Optimal Objective

Let \(y_{im}^t\in\{0,1\}\) indicate whether UAV \(i\) serves UE \(m\) at time \(t\). The service coverage ratio and aggregate access throughput are
\[
\rho_t=\frac{1}{M}\sum_{i\in\mathcal U}\sum_{m\in\mathcal M}y_{im}^{t},
\qquad
C_t=\sum_{i\in\mathcal U}\sum_{m\in\mathcal M}y_{im}^{t}R_{im}^{t}. \tag{5}
\]
Thus, coverage counts UEs that actually receive gateway-connected service, rather than all detected UEs. Throughput sums the rates of the established access links.

We optimize a shared local policy \(\pi_\theta(\mathbf a_i^t\mid o_i^t)\). Its joint execution determines UAV trajectories and, through the association protocol in Section III-B, the resulting service connections. The objective is
\[
\begin{aligned}
\max_\theta\quad&
\mathbb E_{\pi_\theta}\!\left[\sum_{t=0}^{T-1}\gamma^t r_t\right],
\qquad
r_t=\rho_{t+1}+w_\tau\frac{C_{t+1}}{M R_{\rm ref}},\\
\text{s.t.}\quad&
\mathbf p_i^{t+1}\ \text{follows (1)},\quad
\mathbf p_i^t\in\mathcal A,\quad \|\mathbf a_i^t\|_2<1,\\
&y_{im}^{t+1}\in\{0,1\},\quad
\sum_i y_{im}^{t+1}\le1,\quad
\sum_m y_{im}^{t+1}\le K,\\
&y_{im}^{t+1}=0\quad\text{if }m\notin\mathcal F_i^{t+1},
\qquad \forall i,m,t .
\end{aligned}\tag{6}
\]
Here \(w_\tau\) balances coverage and normalized throughput, \(R_{\rm ref}\) is a fixed reference rate, and \(\gamma\) discounts future rewards. The expectation accounts for random initial layouts, UE movement, and policy sampling. Motion constraints limit displacement and keep UAVs within the service area. Association constraints enforce a unique serving UAV, finite capacity, and the discovery, downlink, and gateway conditions in (4).

The reward is computed after movement and association. There is no separate disconnection penalty: users served through an unreachable UAV contribute neither coverage nor throughput. The association variables in (6) describe the outcome of the prescribed protocol, rather than additional outputs to be learned by the actor.

Equation (6) defines the full-episode training objective. Late-episode coverage and throughput are used to evaluate deployment quality after its initial formation; they do not replace the training reward. Numerical parameters and reward weights are reported in the evaluation.

## III. Proposed Method

The framework follows three connected stages: construct a local representation, generate mobility and service proposals, and execute the movement according to gateway hop distance. The following subsections explain the corresponding design choices.

### A. UE Feature Aggregation and Nearby-UAV Observations

As UAVs and UEs move, the number and identities of detected UEs and visible UAV neighbors change, so each UAV must interpret local observations that vary over time. The observation module must represent these changing inputs in a fixed-size form while retaining information about user locations, link quality, and nearby relay opportunities. As shown in Fig. 2, the observation module processes the detected UE set through shared encoding and aggregation, then combines it with fixed local features to form the policy context.

![UE feature encoding, set aggregation, and local-context fusion](figure/无人机用户设备特征编码与融合流程图.png)

*Fig. 2. Local observation processing from left to right: shared UE encoding, mean aggregation with a user-count feature, and fusion with the UAV's own state and nearby-UAV information.*

At the input of the UE branch in Fig. 2, each detected user is represented by
\[
\mathbf u_{im}^t=
\left[
\frac{q_{m,x}^t-p_{i,x}^t}{W},
\frac{q_{m,y}^t-p_{i,y}^t}{H},
\frac{\Gamma_{im,\rm dB}^{\rm UL,t}}{S_\Gamma},
\frac{\Gamma_{im,\rm dB}^{t}}{S_\Gamma},
y_{im}^{t}
\right],\quad m\in\mathcal D_i^t, \tag{7}
\]
where \(S_\Gamma\) is a fixed radio-quality normalization scale. Position and channel quality are supplied by local beacon and feedback messages. Each UE passes through the same encoder. The resulting embeddings are averaged and fused with fixed local features \(\mathbf f_i^t\) and a user-count feature:
\[
\mathbf e_i^t=
\begin{cases}
|\mathcal D_i^t|^{-1}\displaystyle\sum_{m\in\mathcal D_i^t}
\phi_\theta(\mathbf u_{im}^t),&|\mathcal D_i^t|>0,\\
\mathbf0,&\text{otherwise},
\end{cases}
\quad
\mathbf c_i^t=\psi_\theta([\mathbf f_i^t,\mathbf e_i^t,\nu_i^t]),\quad
\nu_i^t=\frac{\log(1+|\mathcal D_i^t|)}{\log(1+K)}. \tag{8}
\]

Following set representation learning [7](https://arxiv.org/abs/1703.06114), the same encoder is applied to every UE, and the aggregate does not depend on their order. Mean pooling controls the dependence of feature magnitude on set size; the separate count feature retains cardinality information. Crucially, aggregation includes all detected users rather than only currently served or highest-quality users. It can therefore expose nearby demand that might become serviceable after movement. The aggregate is a compact summary, not a lossless reconstruction of the UE geometry. At the fusion stage on the right of Fig. 2, this UE summary is combined with the following fixed local context.

The fixed component \(\mathbf f_i^t\) contains the UAV's normalized position, altitude indicator, gateway hop count, and served-user count, together with relative BS positions. The \(N_{\rm nb}\) nearest directly connected UAVs supply identity, relative position, altitude indicator, hop count, and served-user count. Missing neighbor slots are zero-filled. Self and neighbor adjacency vectors are omitted: the policy receives spatial, reachability, and service summaries rather than binary link descriptions indexed by the entire fleet. These summaries are obtained through local control messages. A routing-derived hop count conveys gateway reachability without exposing the full route.

One-step history adds the previous actual displacement, hop count, and detected-user count. Displacement is measured after scaling and reflection, so it describes the motion that actually changed the local environment. This short history offers context for interpreting changes in nearby users and connectivity; it does not reconstruct unobserved network states.

The context encoder combines these inputs into \(\mathbf c_i^t\), which conditions every denoising step of the movement policy. Nearby-UAV observations remain distance-ordered slots; order invariance applies to the UE set.

### B. Diffusion Mobility With Independent SINR-Guided Association

Fig. 3 shows two decision branches that use the same local information. The movement branch uses the context from Section III-A to generate a continuous command. The association branch ranks service-eligible UEs by measured downlink SINR. Separating the branches keeps the learned action space fixed even when the number of detected UEs changes.

![Diffusion-based mobility and independent SINR-guided user association](figure/扩散式移动控制与用户关联流程.png)

*Fig. 3. Diffusion-based movement and SINR-guided user association. Movement commands are scaled before execution; service proposals are checked against the new physical state before each UE selects its serving UAV. The centralized value network is used only during training.*

**Diffusion-based movement.** Several movement directions may be useful under a given local observation. We use a conditional diffusion policy [4](https://arxiv.org/abs/2303.04137) to represent this action distribution. Starting from standard Gaussian noise, the actor applies reverse denoising transitions conditioned on \(\mathbf c_i^t\) [8](https://arxiv.org/abs/2006.11239):
\[
\mathbf z_{i,L}^t\sim\mathcal N(\mathbf0,\mathbf I),\qquad
p_\theta(\mathbf z_{i,\ell-1}^t\mid\mathbf z_{i,\ell}^t,\mathbf c_i^t)
=\mathcal N(\boldsymbol\mu_\theta(\mathbf z_{i,\ell}^t,\mathbf c_i^t,\ell),s_\ell^2\mathbf I),
\qquad
\mathbf a_i^t=\frac{\mathbf z_{i,0}^t}{\sqrt{1+\|\mathbf z_{i,0}^t\|_2^2}}. \tag{9}
\]
Here \(L\) denotes the number of denoising steps and \(s_\ell\) is the prescribed transition standard deviation. Each step refines the movement latent using the same local context. The final mapping places the command inside the unit disk, specifying a continuous direction and speed. The actor generates only a movement command; user-specific scores are not learned.

**SINR-guided association.** The lower branch of Fig. 3 uses link measurements directly. Before movement, UAV \(i\) proposes service to at most \(K\) UEs in its service-eligible set \(\mathcal F_i^t\), ranked by downlink SINR. After UAVs and UEs move, proposals that no longer satisfy the discovery, downlink, or backhaul conditions are removed. Each UE then selects the UAV with the highest pre-movement SINR among its remaining proposals:
\[
\mathcal P_i^t=\operatorname{TopK}_{m\in\mathcal F_i^t}\Gamma_{im}^{t},
\qquad
\mathcal V_m^{t+1}=\{i:m\in\mathcal P_i^t,\ m\in\mathcal F_i^{t+1}\},
\qquad
i_m^{t+1}=\arg\max_{i\in\mathcal V_m^{t+1}}\Gamma_{im}^{t}. \tag{10}
\]
Here \(\mathcal P_i^t\) is the proposal set and \(\mathcal V_m^{t+1}\) contains the UAVs whose proposals remain valid. If this set is empty, UE \(m\) is unserved; otherwise only the selected UAV has \(y_{im}^{t+1}=1\). Ties are resolved by fixed UE or UAV identifiers.

Newly eligible links wait until the next decision, and no refill round is performed. A UAV cannot exceed its capacity because it proposes to at most \(K\) users; each UE accepts at most one proposal. This one-round protocol avoids a global matching procedure, although overlapping or invalidated proposals may leave capacity unused. It is not an optimal matching guarantee.

Movement and association remain coupled through the resulting service and reward. The separation lets the actor learn where to move while measured SINR determines which eligible users to serve. To train the shared actor, we adopt the denoising-transition policy optimization approach of DPPO [5](https://arxiv.org/abs/2409.00588) within centralized training and decentralized execution [9](https://arxiv.org/abs/2103.01955). Training uses the team reward in (6) and a centralized time-factor critic; deployment requires only the local actor and the association rule. DPPO provides the training approach rather than a new optimization algorithm proposed in this work.

### C. Topology-Aware Motion Scaling

Association can reject an infeasible link, but cannot prevent a UAV from disrupting a relay path by moving too far. Moreover, a UAV does not observe all downstream users whose service may depend on its movement. The left panel of Fig. 4 illustrates this risk: movement by an upstream relay can break a link and remove the BS path of downstream UAVs, even when their own access links remain usable. The right panel illustrates the intended response: smaller movements near gateway access reduce disturbance to the relay chain, while UAVs farther along the route retain more freedom to explore.

![Conceptual effect of topology-aware motion scaling](figure/拓扑感知运动缩放对无人机中继网络的影响.png)

*Fig. 4. Illustrative relay-chain disruption and hop-dependent motion moderation. The connected outcome on the right is a possible effect of scaling, not a guarantee that every link is preserved.*

We use the shortest BS hop count as a locally available summary of position in the backhaul topology:
\[
\alpha(h)=
\begin{cases}
\displaystyle\alpha_{\min}+(1-\alpha_{\min})
\frac{1-e^{-k_h(h-1)}}{1-e^{-k_hU}},&1\le h\le U,\\
1,&h=U+1,
\end{cases}
\qquad 0<\alpha_{\min}\le1,\quad k_h>0. \tag{11}
\]
The parameter \(\alpha_{\min}\) sets the minimum mobility, while \(k_h\) controls how quickly mobility is restored as hop count increases.

A direct gateway-access UAV receives the minimum scaling ratio. The ratio increases with hop count, allowing more movement farther along a route; a disconnected UAV retains the original command magnitude. The exponential form provides a monotone, saturating transition instead of assigning a separate speed rule to each relay tier.

The mechanism distinguishes topological hop distance from Euclidean distance to a BS. A nearby UAV may still require a long route, and a short-hop UAV need not be an articulation point. Accordingly, the rule does not claim to identify critical relays or guarantee connectivity. It encodes the preference that movement near gateway access should be more conservative while peripheral exploration remains possible.


---

# 中文对应稿

## 摘要

无人机网络为动态环境中的灵活无线覆盖提供了一种可行方案，尤其适用于地面通信基础设施不可用或受损的场景。然而，有限的局部观测、动态用户分布以及维持无人机间多跳连通的需求，使协同覆盖优化面临挑战。本文提出一种基于扩散模型的多无人机覆盖优化框架，融合分散式决策、SINR引导的用户关联与拓扑感知运动控制。首先，设计完全基于局部信息的观测方案，并利用集合特征提取网络表示邻居无人机状态和动态变化的用户信息。其次，由扩散actor学习连续无人机运动策略，而用户关联由独立的SINR引导Top-K机制处理，以降低联合决策的复杂度。再次，提出基于到基站最短跳数的指数运动缩放策略，自适应调整无人机运动以减缓连通中断。该框架采用集中式训练、分散式执行范式，使各无人机在部署时仅依据局部观测自主决策。仿真结果表明，相比高斯策略基线，所提方法的覆盖率提高16.6个百分点，吞吐量提高199.4 Mbps，并在网络拓扑稳定性维持方面表现出优势。这些结果体现了扩散式运动控制在多无人机通信网络协同控制中的有效性。

**关键词：** 无人机网络；覆盖优化；局部观测；扩散策略；多智能体强化学习。

## I. 引言

将无人机部署为空中接入点，可以在地面基础设施不可用、负载过高或部署成本较大的区域灵活提供无线服务。其机动能力使这类网络适用于灾后通信、临时活动覆盖、偏远地区接入和基础设施巡检等场景。通过结合接入与中继功能，无人机集群能够把服务扩展到地面基站直接覆盖范围之外。随着通信需求在空间上更加分散、在时间上持续变化，多无人机网络有望成为地面基础设施的有效补充。

然而，当每架无人机只能观察环境的一部分时，协同部署仍然困难。用户与无人机运动会使用户进入或离开感知区域、可见邻居不断变化，同一个局部观测也可能对应视野之外不同的网络状态。因此，本地可见的服务机会随时间波动，仅依据附近测量判断有利的动作，可能对全网产生不利影响。另一困难来自通往基站的回传路径：接近更多用户的运动可能破坏中继链路，使下游无人机断联，即使接入链路质量仍然良好，服务也会中断。因此，扩大覆盖与保持网关接入必须协同考虑。

已有研究从不同角度处理无人机部署。覆盖导向的方法结合解析建模与几何优化确定部署位置[1](https://doi.org/10.1109/LCOMM.2016.2578312)，学习式轨迹控制进一步考虑了移动用户和小区间干扰[2](https://arxiv.org/abs/2204.01597)，多跳组网研究则通过多智能体学习处理协作与连通性[3](https://arxiv.org/abs/2505.08448)。这些进展本身尚不足以回答：局部执行策略应如何表示不断变化的用户群体，以及如何根据自身在中继网络中的位置调整运动。截断用户观测可能丢失服务机会，直接拼接大规模邻接描述则增加输入复杂度。此外，当链路测量已能提供有效关联依据时，同时学习运动和逐用户评分还会引入额外决策负担。

本文提出一种基于扩散模型的多无人机覆盖框架，将学习式运动控制与规则式服务关联分离，并把拓扑信息引入运动执行。在集中式训练、分散式执行下，每架无人机仅利用本地测量或交换的信息进行决策。本文包含以下三项贡献：

1. **UE特征聚合与紧凑近邻观测。** 采用共享网络编码全部本地发现UE，再聚合为对用户排序不敏感的表示，并与自身及近邻无人机信息融合。在保留局部需求和中继背景的同时，不输入完整邻接向量。
2. **扩散运动策略与独立SINR引导关联。** 条件扩散actor生成连续运动指令，独立的SINR引导Top-K协议建立服务连接。该分工使学习动作空间不随可见用户数量变化，同时为关联提供明确的物理可行性与容量规则。
3. **拓扑感知运动缩放。** 根据到基站的最短跳数，通过指数函数调整实际运动幅度。对靠近网关接入的节点适度减速，为较大跳数和断联节点保留更强机动性，从执行机制层面支持部署维持。

## II. 系统模型

本节首先定义无人机辅助网络的组成、空间场景和节点运动，再介绍决定UE能否获得服务的接入与回传链路。在此基础上，建立受运动、连通性及服务容量约束的覆盖与吞吐优化目标。

### A. 问题建模（Problem Formulation）

考虑矩形服务区域 \(\mathcal A=[0,W]\times[0,H]\)，其中 \(W\) 和 \(H\) 分别表示区域的宽和长。网络包含无人机集合 \(\mathcal U=\{1,\ldots,U\}\)、地面UE集合 \(\mathcal M=\{1,\ldots,M\}\)，以及固定基站网关集合 \(\mathcal G=\{1,\ldots,G\}\)。如图1所示，无人机既为地面用户提供接入，也为其他无人机提供中继。只有当服务无人机能够直接或经由其他无人机到达基站时，UE才能获得网络服务。

*图1. 无人机辅助接入及通往可用基站的多跳转发。见英文对应位置的场景示意图。阴影区域仅作示意，实际服务须同时满足发现、下行SINR、容量与网关可达条件。*

任务划分为 \(T\) 个时隙，每个时隙长度为 \(\Delta t\)，决策时刻为 \(t\in\{0,\ldots,T-1\}\)。无人机 \(i\) 和UE \(m\) 的水平位置分别为 \(\mathbf p_i^t\) 和 \(\mathbf q_m^t\)。无人机保持固定高度 \(z_{\rm U}\)，UE位于地面，因而三维位置分别为 \(\mathbf x_i^t=(\mathbf p_i^t,z_{\rm U})\) 和 \(\mathbf x_m^t=(\mathbf q_m^t,0)\)。基站 \(g\) 的固定位置为 \(\mathbf b_g\)。各链路距离均根据相应节点的三维位置计算。

无人机初始分布于服务区域，UE按有界随机游走模型独立移动。每架无人机选择单位圆盘内的归一化水平指令 \(\mathbf a_i^t\)，位置按式(1)更新。其中 \(v_{\max}\) 为最大速度，\(\mathcal R_{\mathcal A}\) 表示逐坐标镜面反射。动作前网关跳数 \(h_i^t\) 在II-B节定义，缩放函数 \(\alpha\) 在III-C节介绍。UE采用相同边界规则。初始化分布和具体运动参数在评估章节说明。

每架无人机根据自身局部观测 \(o_i^t\) 决策，而不读取完整网络状态。其运动既改变附近接入条件，也改变回传拓扑。因此，问题是在保持所需基站路径可用的条件下，通过协同运动使更多UE获得服务及有效数据率。

### B. 通信模型（Communication Model）

网络包括无人机—UE接入链路、无人机—无人机中继链路，以及无人机—基站网关链路。接入质量决定哪些UE能够与无人机通信，中继与网关链路则决定该无人机能否把业务转发至基站。

**回传链路与连通性。** 当 \(\|\mathbf x_i^t-\mathbf x_j^t\|_2\le D_{\rm UU}\) 时建立无人机间回传边；当 \(\|\mathbf x_i^t-\mathbf b_g\|_2\le D_{\rm UG}\) 时允许直接接入基站。\(D_{\rm UU}\) 与 \(D_{\rm UG}\) 分别表征两类回传范围。到任意基站的最短边数定义为 \(h_i^t\)：直连为一跳，不可达时编码为 \(U+1\)。基站仅作为路由终点，不在无人机分量之间提供隐含转发。只要各分量分别存在基站路径，就可提供服务。回传容量假定充足，路由摘要在每个决策时刻更新。

**无人机—UE接入与发现。** 以 \(d_{im}^t\) 和 \(\vartheta_{im}^t\) 表示无人机—UE距离和仰角。采用概率视距模型[6](https://doi.org/10.1109/LWC.2014.2342736)，按照式(2)计算平均路径损耗和功率增益。载波频率为 \(f_c\)，光速为 \(c_0\)，其余系数表征传播环境。

每架无人机具有带宽 \(B\)、总功率 \(P\) 和服务容量 \(K\)。每个已服务UE获得固定的 \(B/K\) 带宽及 \(P/K\) 功率。式(3)给出满负载机间复用下的SINR及潜在速率，其中 \(\sigma_{\rm DL}^2\) 为服务信道上的噪声功率。其他无人机均贡献干扰，与其实际负载及联网状态无关。因此，关联改变实际服务链路，不改变模型中的干扰或单链路资源份额。

UE使用与下行正交的资源发送发现信标。忽略信标间干扰时，上行SNR为 \(\Gamma_{im}^{\rm UL,t}=P_{\rm b}g_{im}^t/\sigma_{\rm b}^2\)，其中 \(P_{\rm b}\) 和 \(\sigma_{\rm b}^2\) 分别为信标功率和接收噪声功率。式(4)定义发现集合 \(\mathcal D_i^t\) 与可服务集合 \(\mathcal F_i^t\)。发现集合用于观测，断联无人机也可以感知UE；可服务集合还要求足够的下行质量和有效回传路径。因此，发现用户并不等于提供通信服务。

### C. 优化目标（Optimal Objective）

二元变量 \(y_{im}^t\) 表示无人机 \(i\) 是否在时刻 \(t\) 为UE \(m\) 提供服务。式(5)定义实际服务覆盖率 \(\rho_t\) 和接入侧总吞吐量 \(C_t\)。覆盖仅统计实际获得网关连通服务的UE，而非全部被感知UE；吞吐则对已建立接入链路的数据率求和。

优化对象为共享局部策略 \(\pi_\theta(\mathbf a_i^t\mid o_i^t)\)。各无人机联合执行策略决定运动轨迹，并通过III-B节规定的关联协议形成服务连接。式(6)在运动和服务约束下最大化覆盖与归一化吞吐的加权折扣回报。\(w_\tau\) 平衡两项收益，\(R_{\rm ref}\) 是固定参考速率，\(\gamma\) 为折扣因子。期望涵盖随机初始布局、UE运动和策略采样。

运动约束限制单步位移并使无人机保持在服务区域内。关联约束要求每个UE至多由一架无人机服务、每架无人机的服务人数不超过容量，且实际连接必须同时满足式(4)中的发现、下行与网关可达条件。

奖励在移动并完成关联后计算，不另设断联惩罚：不可达基站的无人机所服务用户不贡献覆盖或吞吐。式(6)中的关联变量描述既定协议产生的结果，不是actor需要额外学习的输出。

式(6)为全回合训练目标。后期覆盖和吞吐用于评价初始展开后的部署质量，并不替代训练奖励。数值参数与奖励权重在评估章节统一报告。

## III. 所提方法

框架包含三个相互衔接的阶段：构造局部表示、生成运动及服务提议、依据网关跳数执行运动。下文分别解释对应的设计选择。

### A. UE特征聚合与近邻无人机观测

随着无人机和UE移动，感知UE与可见邻居无人机的数量和身份不断变化，因此每架无人机需要处理随时间变化的局部观测。观测模块需要将这些变化的输入表示为固定维度的特征，同时保留用户位置、链路质量和附近中继机会的信息。如图2所示，观测模块先对感知UE集合进行共享编码与聚合，再与固定局部特征融合，形成策略上下文。

![UE特征编码、集合聚合与局部上下文融合](figure/无人机用户设备特征编码与融合流程图.png)

*图2. 从左至右的局部观测处理流程：共享UE编码、带人数特征的均值聚合，以及与自身和近邻无人机信息的融合。*

在图2左侧的UE分支入口，式(7)为全部发现UE构造相对位置、上行SNR、下行SINR及本机服务标记，使用固定尺度 \(S_\Gamma\) 归一化链路质量。位置信息和链路质量通过本地信标及反馈获得。式(8)使用共享编码器逐用户提取特征并均值聚合，再与固定特征和感知人数特征融合；空集合输出零。

该设计遵循集合表示学习[7](https://arxiv.org/abs/1703.06114)：所有UE使用同一编码器，聚合结果不依赖输入顺序。均值控制特征幅度随人数变化的影响，单独的人数特征则保留集合规模。尤其是，全部感知用户均参与聚合，而非只保留已服务或链路最强用户，因此能够呈现移动后可能转化为服务的周边需求。聚合结果是紧凑摘要，并非对UE几何分布的无损重建。在图2右侧的融合阶段，UE摘要与下述固定局部信息结合。

固定部分 \(\mathbf f_i^t\) 包含自身归一化位置、高度指示、网关跳数、服务人数及基站相对位置。最近的 \(N_{\rm nb}\) 个直连邻居提供编号、相对位置、高度指示、跳数和服务人数，缺失槽位补零。自身及邻居的邻接向量均不输入策略，以空间、可达性和服务摘要代替按全体无人机编号展开的二元链路描述。上述摘要通过局部控制消息获得；路由协议提供的跳数反映网关可达性，但不暴露整条路径。

一步历史进一步加入上一时刻的真实位移、跳数和感知人数。真实位移取缩放并反射后的结果，因此描述的是实际改变局部环境的运动。这段短历史有助于理解附近用户和连通性的变化，但无法重建未观察到的网络状态。

上下文编码器将这些输入融合为 \(\mathbf c_i^t\)，供运动策略的每一步去噪使用。近邻无人机仍采用按距离排序的槽位；顺序不变性针对UE集合。

### B. 扩散运动策略与独立SINR引导关联

图3展示使用同一局部信息的两条决策分支。运动分支根据III-A节构造的上下文生成连续指令；关联分支根据实测下行SINR对可服务UE排序。两条分支分开处理，使学习动作空间的大小不随感知UE数量变化。

![扩散运动控制与独立SINR引导服务关联](figure/扩散式移动控制与用户关联流程.png)

*图3. 扩散运动与SINR引导用户关联。运动指令经缩放后执行，服务提议根据新的物理状态进行检查，随后由每个UE选择服务无人机。集中式价值网络仅用于训练。*

**扩散运动生成。** 同一局部观测下可能存在多个有用的运动方向，因此采用条件扩散策略[4](https://arxiv.org/abs/2303.04137)表示动作分布。式(9)从标准高斯噪声开始，在局部上下文 \(\mathbf c_i^t\) 的条件下执行反向去噪转移[8](https://arxiv.org/abs/2006.11239)。其中，\(L\) 为去噪步数，\(s_\ell\) 为预设转移标准差。每一步利用相同上下文细化运动latent，最终将其映射到单位圆盘内，确定连续的运动方向和速度。Actor只生成运动指令，不学习逐用户评分。

**SINR引导关联。** 图3下方分支直接使用链路测量。移动前，无人机 \(i\) 从可服务集合 \(\mathcal F_i^t\) 中按下行SINR选择至多 \(K\) 个UE并发出服务提议。无人机和UE移动后，删除不再满足感知、下行或回传条件的提议。随后，每个UE按照式(10)，从仍然有效的提议中选择动作前SINR最高的无人机。

其中，\(\mathcal P_i^t\) 表示提议集合，\(\mathcal V_m^{t+1}\) 表示对UE \(m\) 的提议仍然有效的无人机集合。该集合为空时UE不获得服务；否则仅被选中的无人机满足 \(y_{im}^{t+1}=1\)。平局按固定UE或UAV编号处理。

新出现的合法链路等待下一次决策，不进行补位。每架无人机最多向 \(K\) 个用户提议，因此不会超出容量；每个UE至多接受一个提议。这种一轮协议无需全局匹配，但重叠或失效的提议可能造成容量闲置，并不保证最优匹配。

运动与关联仍通过最终服务结果和奖励相互影响。这种分离让actor学习向哪里移动，同时由实测SINR决定服务哪些合格用户。共享actor采用DPPO的去噪转移策略优化方法[5](https://arxiv.org/abs/2409.00588)，在集中式训练、分散式执行框架下训练[9](https://arxiv.org/abs/2103.01955)。训练使用式(6)的团队奖励与集中式时间因子critic；部署时仅需局部actor和关联规则。DPPO是本文采用的训练方法，而非本文新提出的优化算法。

### C. 拓扑感知运动缩放

关联协议可以拒绝失效链路，却不能防止无人机因运动过大而破坏中继路径。同时，一架无人机无法观察其运动可能影响的全部下游用户。图4左侧说明了这一风险：上游中继的运动可能使一条链路断开，导致下游无人机失去到基站的路径，即使其自身接入链路仍然可用。右侧展示预期的调节方式：靠近网关接入的无人机减小运动幅度，以减少对中继链的扰动；路径外围的无人机则保留更多探索空间。

![拓扑感知运动缩放对中继链路的影响](figure/拓扑感知运动缩放对无人机中继网络的影响.png)

*图4. 中继链路中断与跳数相关运动缩放的机制示意。右侧的连通状态只表示缩放可能产生的效果，不代表每条链路都得到保证。*

我们采用到基站的最短跳数作为可通过本地获得的回传拓扑位置摘要，按式(11)计算缩放比例。其中，\(\alpha_{\min}\) 决定最低机动程度，\(k_h\) 控制运动比例随跳数恢复的速度。

直连网关的无人机使用最小运动比例，比例随跳数增大而增加，断联无人机保留原指令幅度。指数形式提供单调且趋于饱和的变化过程，无需为每个中继层级单独设置规则。

该机制使用拓扑跳数而非到基站的欧氏距离：几何位置接近基站的无人机仍可能需要较长路径，跳数较少的无人机也未必是割点。因此，缩放不等价于关键中继识别，也不保证连通性。它表达的设计偏好是：靠近网关接入的运动应更加谨慎，同时保留外围探索能力。


---

## References / 共用参考文献

[1] M. Mozaffari, W. Saad, M. Bennis, and M. Debbah, “Efficient deployment of multiple unmanned aerial vehicles for optimal wireless coverage,” *IEEE Communications Letters*, vol. 20, no. 8, pp. 1647–1650, 2016. [DOI](https://doi.org/10.1109/LCOMM.2016.2578312) · [Author full text](https://arxiv.org/html/1606.01962).

[2] B. Omoniwa, B. Galkin, and I. Dusparic, “Optimising energy efficiency in UAV-assisted networks using deep reinforcement learning,” *IEEE Wireless Communications Letters*, 2022. [IEEE record](https://ieeexplore.ieee.org/document/9757149) · [Author full text](https://arxiv.org/html/2204.01597).

[3] Y. Xu et al., “Scalable UAV multi-hop networking via multi-agent reinforcement learning with large language models,” *IEEE Transactions on Mobile Computing*, 2026. [DOI](https://doi.org/10.1109/TMC.2026.3669346) · [Author full text](https://arxiv.org/html/2505.08448v2).

[4] C. Chi et al., “Diffusion policy: Visuomotor policy learning via action diffusion,” *Robotics: Science and Systems*, 2023. [Author record](https://arxiv.org/abs/2303.04137).

[5] A. Z. Ren et al., “Diffusion policy policy optimization,” *International Conference on Learning Representations*, 2025. [Author full text](https://arxiv.org/html/2409.00588v3) · [Official implementation](https://github.com/irom-princeton/dppo).

[6] A. Al-Hourani, S. Kandeepan, and S. Lardner, “Optimal LAP altitude for maximum coverage,” *IEEE Wireless Communications Letters*, vol. 3, no. 6, pp. 569–572, 2014. [DOI](https://doi.org/10.1109/LWC.2014.2342736).

[7] M. Zaheer et al., “Deep sets,” *Advances in Neural Information Processing Systems*, 2017. [Author record](https://arxiv.org/abs/1703.06114).

[8] J. Ho, A. Jain, and P. Abbeel, “Denoising diffusion probabilistic models,” *Advances in Neural Information Processing Systems*, 2020. [Author record](https://arxiv.org/abs/2006.11239).

[9] C. Yu et al., “The surprising effectiveness of PPO in cooperative, multi-agent games,” *Advances in Neural Information Processing Systems*, 2022. [Author record](https://arxiv.org/abs/2103.01955).
