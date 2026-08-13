package kr.co.wooram.staff.home;

import org.springframework.stereotype.Controller;
import org.springframework.ui.Model;
import org.springframework.web.bind.annotation.GetMapping;
import org.springframework.web.bind.annotation.PathVariable;

@Controller
public class HomeController {
    private final AiClient aiClient;

    public HomeController(AiClient aiClient) {
        this.aiClient = aiClient;
    }

    @GetMapping("/")
    public String home(Model model) {
        model.addAttribute("customerId", "C001");
        model.addAttribute("prediction", aiClient.getPrediction("C001"));
        return "staff-home";
    }

    @GetMapping("/staff/customers/{customerId}")
    public String customerDetail(@PathVariable String customerId, Model model) {
        model.addAttribute("customerId", customerId);
        model.addAttribute("prediction", aiClient.getPrediction(customerId));
        return "staff-home";
    }
}
