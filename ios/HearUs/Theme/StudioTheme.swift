import SwiftUI

/// Refined Studio Dark + Native iOS palette inspired by guitarist.tools Studio & Apple Pro Audio apps.
enum StudioTheme {
    static let canvas = Color(red: 0.082, green: 0.102, blue: 0.118)        // #151A1E deep obsidian slate
    static let card = Color(red: 0.125, green: 0.153, blue: 0.176)          // #20272D elevated card
    static let cardSelected = Color(red: 0.114, green: 0.188, blue: 0.196)  // subtle teal-tinted active surface
    static let well = Color(red: 0.067, green: 0.086, blue: 0.102)          // #11161A sunken meter well
    static let hairline = Color.white.opacity(0.08)

    static let accent = Color(red: 0.392, green: 0.875, blue: 0.800)        // #64DFCC studio mint teal
    static let accentDeep = Color(red: 0.078, green: 0.722, blue: 0.651)    // #14B8A6
    static let speaking = Color(red: 0.204, green: 0.827, blue: 0.600)      // #34D399
    static let warning = Color(red: 0.984, green: 0.749, blue: 0.141)       // #FBBF24
    static let danger = Color(red: 0.973, green: 0.443, blue: 0.443)        // #F87171

    static let textPrimary = Color(red: 0.922, green: 0.953, blue: 0.965)   // #EBF3F6
    static let textSecondary = Color(red: 0.620, green: 0.690, blue: 0.729) // #9EB0BA
    static let textMuted = Color(red: 0.451, green: 0.525, blue: 0.569)     // #738691
}

extension Color {
    init(hex: String) {
        let cleaned = hex.trimmingCharacters(in: CharacterSet.alphanumerics.inverted)
        var int: UInt64 = 0
        Scanner(string: cleaned).scanHexInt64(&int)
        let r, g, b: Double
        if cleaned.count == 6 {
            r = Double((int >> 16) & 0xFF) / 255.0
            g = Double((int >> 8) & 0xFF) / 255.0
            b = Double(int & 0xFF) / 255.0
        } else {
            r = 0.39; g = 0.87; b = 0.80
        }
        self.init(red: r, green: g, blue: b)
    }
}
