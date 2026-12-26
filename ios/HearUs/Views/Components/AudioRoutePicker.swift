import AVKit
import SwiftUI

/// Native iOS AirPlay / AirPods / Bluetooth audio output route picker.
struct AudioRoutePicker: UIViewRepresentable {
    var tintColor: UIColor = UIColor(red: 0.392, green: 0.875, blue: 0.800, alpha: 1.0)
    var activeTintColor: UIColor = UIColor(red: 0.204, green: 0.827, blue: 0.600, alpha: 1.0)

    func makeUIView(context: Context) -> AVRoutePickerView {
        let picker = AVRoutePickerView()
        picker.tintColor = tintColor
        picker.activeTintColor = activeTintColor
        picker.prioritizesVideoDevices = false
        picker.backgroundColor = .clear
        return picker
    }

    func updateUIView(_ uiView: AVRoutePickerView, context: Context) {
        uiView.tintColor = tintColor
        uiView.activeTintColor = activeTintColor
    }
}
