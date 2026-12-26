import SwiftUI

/// Native iOS circular monogram avatar with an optional live speaking ring.
struct VoiceAvatar: View {
    let name: String
    let hexColor: String
    var size: CGFloat = 42
    var isSpeaking: Bool = false
    var isSelected: Bool = false

    private var initials: String {
        let parts = name.split(separator: " ").prefix(2)
        let chars = parts.compactMap { $0.first }.map { String($0).uppercased() }
        return chars.isEmpty ? "?" : chars.joined()
    }

    var body: some View {
        let baseColor = Color(hex: hexColor)
        ZStack {
            if isSpeaking {
                Circle()
                    .stroke(StudioTheme.speaking.opacity(0.45), lineWidth: 2.5)
                    .frame(width: size + 7, height: size + 7)
            }
            Circle()
                .fill(
                    LinearGradient(
                        colors: [baseColor.opacity(0.95), baseColor.opacity(0.68)],
                        startPoint: .topLeading,
                        endPoint: .bottomTrailing
                    )
                )
                .frame(width: size, height: size)
                .overlay(
                    Circle()
                        .strokeBorder(
                            isSelected ? StudioTheme.accent : Color.white.opacity(0.14),
                            lineWidth: isSelected ? 2 : 0.75
                        )
                )
            Text(initials)
                .font(.system(size: size * 0.39, weight: .semibold, design: .rounded))
                .foregroundStyle(.white)
        }
    }
}
