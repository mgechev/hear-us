import SwiftUI

/// Smooth 5-bar real-time studio audio meter driven by live mic/voice RMS.
struct LiveLevelBars: View {
    let level: Float
    let active: Bool
    var color: Color = StudioTheme.accent
    var barCount: Int = 5
    var maxHeight: CGFloat = 22

    private static let shapeWeights: [Double] = [0.52, 0.86, 1.0, 0.78, 0.48]

    var body: some View {
        HStack(alignment: .center, spacing: 3) {
            ForEach(0..<barCount, id: \.self) { idx in
                let weight = Self.shapeWeights[idx % Self.shapeWeights.count]
                let scaled = active ? max(0.18, min(1.0, Double(level) * 1.15 * weight)) : 0.16
                Capsule(style: .continuous)
                    .fill(active ? color : StudioTheme.textMuted.opacity(0.4))
                    .frame(width: 3.5, height: max(4, maxHeight * scaled))
                    .animation(.easeOut(duration: 0.10), value: scaled)
            }
        }
        .frame(height: maxHeight)
        .accessibilityHidden(true)
    }
}
