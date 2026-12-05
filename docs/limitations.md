# Limitations, Future Scope, Conclusion & References

## 1. Limitations
- **Synthetic Telemetry**: All traffic volumes, connection frequencies, and worm-like scanning behaviors are generated from parameterized Gaussian/Beta distributions rather than live packet captures.
- **Single-Host In-Memory Graph**: The simulator models logical overlay edges in `NetworkX` without transport-layer latency, packet loss, NAT traversal, or cryptographic peer identity verification.
- **Static Threshold Calibration**: Anomaly score thresholds (`suspicious_threshold`, `high_risk_threshold`) are configured relative to the synthetic training distribution and would require adaptive recalibration on real-world NetFlow/IPFIX telemetry.
- **Theoretical Propagation**: Module C models probabilistic graph diffusion rather than actual exploit mechanics, vulnerability heterogeneity, or OS-level patching.

## 2. Future Scope
- **Federated / Decentralized Detection**: Allow virtual peers to exchange privacy-preserving anomaly digests rather than relying on a centralized SOC collector.
- **Temporal Sequence Models**: Incorporate sliding-window LSTM or Temporal Graph Networks (TGN) to capture slow-rate ("low-and-slow") probing across multiple time steps.
- **Adversarial Robustness Testing**: Evaluate detector resilience against evasion tactics where synthetic anomalies mimic normal traffic volume while slowly shifting peer targets.

## 3. Conclusion
This project demonstrates that behavioral feature extraction combined with unsupervised Isolation Forest anomaly detection can effectively identify synthetic worm-like peer scanning in simulated P2P overlays. Coupled with automated node isolation and audit logging, the defensive pipeline significantly reduces theoretical blast radius while preserving normal peer connectivity.

## 4. References (Verifiable Sources)
1. Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). *Isolation Forest*. 2008 Eighth IEEE International Conference on Data Mining (ICDM), pp. 413–422.
2. Watts, D. J., & Strogatz, S. H. (1998). *Collective dynamics of 'small-world' networks*. Nature, 393(6684), 440–442.
3. Barabási, A.-L., & Albert, R. (1999). *Emergence of scaling in random networks*. Science, 286(5439), 509–512.
4. Staniford, S., Paxson, V., & Weaver, N. (2002). *How to 0wn the Internet in Your Spare Time*. Proceedings of the 11th USENIX Security Symposium.
5. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research (JMLR), 12, 2825–2830.
6. Hagberg, A. A., Schult, D. A., & Swart, P. J. (2008). *Exploring Network Structure, Dynamics, and Function using NetworkX*. Proceedings of the 7th Python in Science Conference (SciPy 2008), pp. 11–15.
